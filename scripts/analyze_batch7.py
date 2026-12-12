#!/usr/bin/env python
"""Pre-registered Batch-7 contrasts (docs/NEXT_BATCH7_PLAN.md) + two-part lin regression, from per_pair.parquet of P64 / P65 (schema of P62 / P63).
Usage (real run):   python batch7_contrasts.py --runs <dir containing runs/P64 runs/P65> --exps P64:g3 P65:g2 --fidelity <T22-like csv or PF fidelity.csv> --out out_b7
Usage (self-test on P62/P63 with placeholder arms):  python batch7_contrasts.py --test
Method: per cell (task, layer) pair bootstrap (B draws, the SAME resampled pairs for every arm), capture = mean over the rank-8 DAS seeds of ratio of means
(mean(D_cond-D_B)/mean(D_full-D_B), the headline definition). Hierarchy: pairs within cell < cells (tasks) within layer < layers within model; model is fixed (results per model;
'pooled' = mean of model means). Layer-cluster bootstrap with nb draws; Bonferroni over the 4 pre-registered contrasts (C1, C2a, C2b, C3): CI level 1-0.05/4 = 98.75 %.
Arm names are mapped with --arm role=name so the script works whatever the add-on suffixes are. Cell filter of the plan: gap >= 0.05 (full_A vs feat_A_errB, NLDR) on the base dictionary, --no-gap-filter to disable.
"""
import argparse, glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd

ALPHA = 0.05 / 4
COLS = ['pair_id', 'task', 'layer', 'sae', 'condition', 'estimator', 'logit_A', 'logit_B', 'f_pilot', 'donor_status']
DEFAULT_ARMS = dict(lin='lin', slin='slin', iso='iso', mslin='mslin', near='nrslin', far='fslin')

def load_exp(root, exp, arms, feat_prefix, true_prefix):
    fs = glob.glob(f"{root}/runs/{exp}/*/per_pair.parquet") or glob.glob(f"{root}/{exp}/*/per_pair.parquet")
    d = pd.concat([pd.read_parquet(f, columns=COLS) for f in fs]); d = d[d.f_pilot.astype(bool)]
    d['D'] = d.logit_A - d.logit_B
    d['addon'] = d.sae.str.split('__').str[1].fillna('base'); d['base'] = d.sae.str.split('__').str[0]
    cells = {}
    for (task, layer), g in d.groupby(['task', 'layer']):
        cb = g[(g.condition == 'clean_B') & (g.addon == 'base')].drop_duplicates('pair_id').set_index('pair_id').D
        ca = g[(g.condition == 'clean_A') & (g.addon == 'base')].drop_duplicates('pair_id').set_index('pair_id').D
        fA = g[(g.condition == 'full_A') & (g.addon == 'base')].drop_duplicates('pair_id').set_index('pair_id').D
        eB = g[(g.condition == 'feat_A_errB') & (g.addon == 'base')].drop_duplicates('pair_id').set_index('pair_id').D
        gd = g[g.estimator.str.startswith('das8') & g.condition.str.startswith(('feat_A_along_U', 'full_along_U'))]
        gd = gd[gd.donor_status.isin(['ok', 'relaxed', 'n/a'])] if 'donor_status' in gd else gd
        def get(cond, addon):
            x = gd[(gd.condition == cond) & (gd.addon == addon)].drop_duplicates(['estimator', 'pair_id'])
            return x.pivot(index='pair_id', columns='estimator', values='D')
        full = get('full_along_U', 'base'); ests = list(full.columns)
        arr = {'base': get('feat_A_along_U', 'base')}
        for role, name in arms.items():
            a = get('feat_A_along_U', name)
            if len(a): arr[role] = a
        scal = {}
        for pre, key, addon in ((feat_prefix, 'feat', 'base'), (true_prefix, 'true', 'base')):
            for c in sorted(set(gd.condition)):
                if c.startswith(pre) and c[len(pre):].isdigit():
                    scal.setdefault(key, {})[int(c[len(pre):]) / 100.0] = get(c, addon)
        ids = full.index.intersection(cb.index)
        for a in list(arr.values()) + [x for s in scal.values() for x in s.values()]: ids = ids.intersection(a.index)
        ids = np.array(sorted(ids)); n = len(ids)
        if n < 10: continue
        cbv = cb.loc[ids].values
        eff = lambda df: np.stack([df.loc[ids, e].values - cbv for e in ests])
        gapv = np.nan
        if len(fA) and len(eB) and len(ca):
            ix = ids; den = (ca.loc[ix] - cb.loc[ix]).mean(); gapv = ((fA.loc[ix] - eB.loc[ix]).mean() / den) if abs(den) > 1e-9 else np.nan
        cells[(task, layer)] = dict(n=n, full=eff(full), arr={k: eff(v) for k, v in arr.items()},
                                   scal={k: {p: eff(v) for p, v in s.items()} for k, s in scal.items()}, gap=gapv)
    return cells

def cap(e, full, i): return np.mean(e[:, i].mean(1) / full[:, i].mean(1))

def boot_cell(c, B, rng):
    n = c['n']; I = [np.arange(n)] + [rng.integers(0, n, n) for _ in range(B)]
    out = {'cap': {k: np.array([cap(v, c['full'], i) for i in I]) for k, v in c['arr'].items()}, 'curves': {}}
    for key, s in c['scal'].items():
        ps = sorted(s); out['curves'][key] = (np.array(ps), np.stack([[cap(s[p], c['full'], i) for p in ps] for i in I]))  # (B+1, nP), normalised by full effect at p=1
    return out

def interp_T(ps, curve, cvec):
    """true curve (normalised by the p=1 effect) at p = capture; adds the anchors T(0)=0 and T(1)=1 (full write-back by definition)."""
    out = np.empty(len(cvec))
    for j, cj in enumerate(cvec):
        x = np.r_[0.0, ps, 1.0]; y = np.r_[0.0, curve[j], 1.0]; o = np.argsort(x); out[j] = np.interp(cj, x[o], y[o])
    return out

def hier(cells, boots, f, nb, rng, agg=None):
    """cells: dict model -> list of (task, layer). f(cell_key_model, j) -> vector; agg(list of vectors) -> scalar (default mean). Returns {model: (point, lo, hi)} and pooled."""
    res = {}
    for m, keys in cells.items():
        layers = sorted(set(k[1] for k in keys)); by = {L: [k for k in keys if k[1] == L] for L in layers}
        ag = agg or (lambda V: float(np.mean(V)))
        pt = ag([f(m, k, 0) for k in keys]); dr = np.empty(nb)
        for b in range(nb):
            V = []
            for L in rng.choice(layers, len(layers)):
                ks = by[L]
                for i in rng.integers(0, len(ks), len(ks)): V.append(f(m, ks[i], int(rng.integers(1, B_GLOBAL + 1))))
            dr[b] = ag(V)
        res[m] = (pt, dr)
    return res

def summarise(res, alpha=ALPHA):
    rows = {}
    for m, (pt, dr) in res.items(): rows[m] = (pt, *np.percentile(dr, [100 * alpha / 2, 100 * (1 - alpha / 2)]))
    if len(res) > 1:
        pts = np.mean([v[0] for v in res.values()]); drs = np.mean([v[1] for v in res.values()], axis=0)
        rows['pooled'] = (pts, *np.percentile(drs, [100 * alpha / 2, 100 * (1 - alpha / 2)]))
    return rows

def ols(X, y): return np.linalg.lstsq(np.c_[np.ones(len(y)), X], y, rcond=None)[0]

def main():
    global B_GLOBAL
    ap = argparse.ArgumentParser(); ap.add_argument('--runs'); ap.add_argument('--exps', nargs='+', default=['P64:g3', 'P65:g2'])
    ap.add_argument('--arm', action='append', default=[], help='role=name, roles: lin slin iso mslin near far'); ap.add_argument('--fidelity')
    ap.add_argument('--feat-prefix', default='feat_A_along_U_s'); ap.add_argument('--true-prefix', default='full_along_U_s')
    ap.add_argument('--boot', type=int, default=300); ap.add_argument('--nb', type=int, default=3000); ap.add_argument('--no-gap-filter', action='store_true')
    ap.add_argument('--out', default='out_b7'); ap.add_argument('--test', action='store_true'); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); B_GLOBAL = a.boot; rng = np.random.default_rng(a.seed)
    arms = dict(DEFAULT_ARMS); arms.update(dict(x.split('=') for x in a.arm))
    exps = [x.split(':') for x in a.exps]
    if a.test:   # placeholders on P62/P63: iso<-rlin, mslin<-plin, near<-linr256, far<-linr64; no true-scaled arm exists there -> C3 uses P60/P61 features-only curve as the 'true' placeholder
        a.runs = a.runs or '/tmp/claude-1002/-home-prakhar-dev-legend479-MILP-prism-sae-dark-matter/7a573450-dd0b-4788-b49e-ed5d9beb57d0/scratchpad/res/x9/results_server/pilot-x9-server'
        exps = [['P62', 'g3'], ['P63', 'g2']]; arms.update(iso='rlin', mslin='plin', near='linr256', far='linr64'); a.no_gap_filter = True
        a.fidelity = a.fidelity or '/home/prakhar/dev/legend479/MILP/prism_sae_dark_matter/paper_artifacts/tables/T22_control_fidelity.csv'
    Path(a.out).mkdir(exist_ok=True, parents=True)
    cells, boots = {}, {}
    for exp, m in exps:
        cs = load_exp(a.runs, exp, arms, a.feat_prefix, a.true_prefix)
        if a.test:   # placeholder 'true' curve: attach P60/P61 features-only curve of matching cells
            ref = load_exp(a.runs, 'P60' if m == 'g3' else 'P61', {}, a.feat_prefix, a.true_prefix)
            for k, c in cs.items():
                if k in ref and 'feat' in ref[k]['scal']: c['scal'] = {'feat': ref[k]['scal']['feat'], 'true': ref[k]['scal']['feat']}; c['full'] = c['full']  # curves normalised by their own full below
                if k in ref: c['_ref_full'] = ref[k]['full']
        for k, c in cs.items():
            if not a.no_gap_filter and not (c['gap'] >= 0.05): continue
            cells.setdefault(m, []).append(k)
            if a.test and '_ref_full' in c:
                c2 = dict(c); c2['full'] = c['_ref_full']; c2['arr'] = c['arr']; bt = boot_cell(dict(n=c['n'], full=c['full'], arr=c['arr'], scal={}), a.boot, rng)
                bs = boot_cell(dict(n=c['n'], full=c['_ref_full'], arr={'base': c['scal']['feat'][1.0] if 1.0 in c['scal']['feat'] else c['arr']['base']}, scal=c['scal']), a.boot, rng); bt['curves'] = bs['curves']; boots[(m,) + k] = bt
            else: boots[(m,) + k] = boot_cell(c, a.boot, rng)
    cells = {m: [k for k in ks if (m,) + k in boots] for m, ks in cells.items()}
    log = [f"cells per model: " + ', '.join(f"{m}: {len(k)} cells / {len(set(x[1] for x in k))} layers" for m, k in cells.items()), f"arms: {arms}", f"Bonferroni alpha {ALPHA:.4f} (CI level {100*(1-ALPHA):.2f} %)"]
    cap_ = lambda m, k, j, r: boots[(m,) + k]['cap'][r][j]
    d = lambda m, k, j, r: cap_(m, k, j, r) - cap_(m, k, j, 'base')
    out = {}
    def has(m, r): return all(r in boots[(m,) + k]['cap'] for k in cells[m])
    # C1: lin - iso >= 0.15, and iso >= 0.8 lin (reframe)
    if all(has(m, 'iso') and has(m, 'lin') for m in cells):
        out['C1_lin_minus_iso'] = summarise(hier(cells, boots, lambda m, k, j: d(m, k, j, 'lin') - d(m, k, j, 'iso'), a.nb, rng))
        out['C1_iso_over_lin_ratio_of_sums'] = summarise(hier(cells, boots, lambda m, k, j: np.array([d(m, k, j, 'iso'), d(m, k, j, 'lin')]), a.nb, rng, agg=lambda V: np.sum([v[0] for v in V]) / np.sum([v[1] for v in V])))
        def slope(V):  # rising with deficit: slope of (d_lin - d_iso) on deficit
            V = np.array(V); return ols(V[:, 1:2], V[:, 0])[1] if V[:, 1].std() > 1e-9 else np.nan
        out['C1_slope_of_(lin-iso)_on_deficit'] = summarise(hier(cells, boots, lambda m, k, j: np.array([d(m, k, j, 'lin') - d(m, k, j, 'iso'), 1 - cap_(m, k, j, 'base')]), a.nb, rng, agg=slope))
    # C2a, C2b
    if all(has(m, 'slin') and has(m, 'mslin') for m in cells):
        rat = lambda r1, r2: (lambda m, k, j: np.array([d(m, k, j, r1), d(m, k, j, r2)]), lambda V: np.sum([v[0] for v in V]) / np.sum([v[1] for v in V]))
        f, g = rat('slin', 'mslin'); out['C2a_slin_over_mslin_ratio_of_sums'] = summarise(hier(cells, boots, f, a.nb, rng, agg=g))
        out['C2a_slin_minus_2mslin'] = summarise(hier(cells, boots, lambda m, k, j: d(m, k, j, 'slin') - 2 * d(m, k, j, 'mslin'), a.nb, rng))
    if all(has(m, 'near') and has(m, 'far') for m in cells):
        f, g = (lambda m, k, j: np.array([d(m, k, j, 'near'), d(m, k, j, 'far')]), lambda V: np.sum([v[0] for v in V]) / np.sum([v[1] for v in V]))
        out['C2b_near_over_far_ratio_of_sums'] = summarise(hier(cells, boots, f, a.nb, rng, agg=g))
        out['C2b_near_minus_1.5far'] = summarise(hier(cells, boots, lambda m, k, j: d(m, k, j, 'near') - 1.5 * d(m, k, j, 'far'), a.nb, rng))
    # C3: T_true(p = capture) - capture
    if all('true' in boots[(m,) + k]['curves'] for m in cells for k in cells[m]):
        def c3(m, k, j):
            ps, cv = boots[(m,) + k]['curves']['true']; cj = cap_(m, k, j, 'base'); return interp_T(ps, cv[j:j + 1], [cj])[0] - cj
        out['C3_true_at_p=capture_minus_capture'] = summarise(hier(cells, boots, c3, a.nb, rng))
        # features-only vs true curves at p=1.5 and 2 (descriptive)
        for p in (1.5, 2.0):
            for m in cells:
                pass
    # two-part lin regression: d_lin = a + b FVU_base + c deficit
    if a.fidelity and all(has(m, 'lin') for m in cells):
        fid = pd.read_csv(a.fidelity); fid = fid[fid.addon == 'base'] if 'addon' in fid else fid
        fv = {}
        for r in fid.itertuples():
            fv[(r.layer)] = float(r.fvu)  # per layer dictionary (same dictionaries as the cells)
        for m, ks in cells.items():
            ks2 = [k for k in ks if k[1] in fv]
            def coef(V): V = np.array(V); return ols(V[:, 1:], V[:, 0]) if len(V) > 3 else np.full(3, np.nan)
            f = lambda m_, k, j: np.array([d(m_, k, j, 'lin'), fv[k[1]], 1 - cap_(m_, k, j, 'base')])
            pt = coef([f(m, k, 0) for k in ks2]); layers = sorted(set(k[1] for k in ks2)); dr = []
            for _ in range(a.nb):
                V = []
                for L in rng.choice(layers, len(layers)):
                    kk = [k for k in ks2 if k[1] == L]
                    for i in rng.integers(0, len(kk), len(kk)): V.append(f(m, kk[i], int(rng.integers(1, B_GLOBAL + 1))))
                dr.append(coef(V))
            dr = np.array(dr); q = np.nanpercentile(dr, [2.5, 97.5], axis=0)
            out[f'two_part_{m}'] = {n: (float(pt[i]), float(q[0][i]), float(q[1][i])) for i, n in enumerate(['intercept', 'b_FVU_base', 'c_deficit'])}
            out[f'two_part_{m}']['n_cells'] = len(ks2); out[f'two_part_{m}']['n_layers'] = len(layers)
    # verdicts
    ver = []
    def g(name, m): return out[name][m]
    for m in cells:
        if 'C1_lin_minus_iso' in out:
            p, lo, hi = g('C1_lin_minus_iso', m); r = g('C1_iso_over_lin_ratio_of_sums', m)[0]
            ver.append(f"[{m}] C1 lin-iso {p:+.3f} [{lo:+.3f},{hi:+.3f}] -> " + ('PASS (more than un-shrinking)' if p >= 0.15 and lo > 0 else 'FAIL') + f"; iso/lin {r:.2f} -> " + ('REFRAME (iso >= 0.8 lin)' if r >= 0.8 else 'no reframe'))
        if 'C2a_slin_over_mslin_ratio_of_sums' in out:
            p, lo, hi = g('C2a_slin_over_mslin_ratio_of_sums', m); pd_, lod, _ = g('C2a_slin_minus_2mslin', m)
            ver.append(f"[{m}] C2a slin-2*mslin {pd_:+.3f} (Bonferroni lo {lod:+.3f}) [decision]; ratio of sums {p:.2f} [{lo:.2f},{hi:.2f}] (descriptive, unstable when mslin gain ~ 0) -> " + ('PASS' if pd_ >= 0 and lod > 0 else 'FAIL'))
        if 'C2b_near_over_far_ratio_of_sums' in out:
            p, lo, hi = g('C2b_near_over_far_ratio_of_sums', m); pn, lon, _ = g('C2b_near_minus_1.5far', m); ver.append(f"[{m}] C2b near-1.5*far {pn:+.3f} (lo {lon:+.3f}) [decision]; ratio {p:.2f} [{lo:.2f},{hi:.2f}] -> " + ('PASS' if pn >= 0 and lon > 0 else 'FAIL') + ' (density-matching from threshold_stats still to be checked separately)')
        if 'C3_true_at_p=capture_minus_capture' in out:
            p, lo, hi = g('C3_true_at_p=capture_minus_capture', m); bracket = all(boots[(m,) + k]['curves']['true'][0].min() < cap_(m, k, 0, 'base') for k in cells[m])
            verdict = ('UNTESTABLE: the true-scaling grid has no p below the capture in some cells (T(p) anchored on the line 0..1)' if not bracket else
                       ('PURE ATTENUATION wording allowed (CI inside +-0.05)' if lo > -0.05 and hi < 0.05 else 'state: mean attenuation plus pair-specific residual'))
            ver.append(f"[{m}] C3 true(p=cap)-cap {p:+.3f} [{lo:+.3f},{hi:+.3f}] -> " + verdict)
    for l in log + [''] + ver: print(l)
    print(json.dumps({k: v for k, v in out.items()}, indent=1, default=float)[:6000])
    Path(a.out, 'contrasts.json').write_text(json.dumps(out, indent=1, default=float)); Path(a.out, 'verdicts.txt').write_text('\n'.join(log + [''] + ver))

if __name__ == '__main__': main()
