#!/usr/bin/env python
"""DEV: tables and verdicts of the batch-2 repair experiments (branch batch2-repair; docs/NEXT_BATCH_PLAN.md H1, H2, H5, H6).

    python scripts/make_repair.py --runs results_server/pilot-x2-server/runs --out analysis/batch2_repair
    python scripts/make_repair.py --runs tests/_tiny_runs --out /tmp/repair --boot 20          # plumbing check

Reads P23-P27 (per_pair.parquet) and the PF fidelity runs. A cell's dictionary is `<base>__<add-on>` (harness.dicts.parse_addon).
  gap      NLDR(full_A) - NLDR(feat_A_errB): the task state lost when only the dictionary's reconstruction is copied from the clean run
  closure  (gap_base - gap_addon) / gap_base: the share of that gap the add-on removes (pair bootstrap CI); NaN when gap_base < GAP_MIN
           (a ratio with a tiny denominator says nothing: reported, never counted)
  capture  NLDR(feat_A_along_U) / NLDR(full_along_U), mean over the independent DAS seeds; dcapture = capture - capture of the base
  dCE      ce_delta(add-on) - ce_delta(base) from the PF job (held-out generic text; < 0 = the add-on lowers the splice cost)
Outputs (<out>/): repair_cells.csv, repair_curves.csv (closure by family, oracle flag and k), REPAIR.md (verdicts).
Decision rules (written before the run, docs/NEXT_BATCH_PLAN.md section 5):
  H1  per task with a stable gap, at k in {2, 8, 32}: the best of sens / fis (predicted) closes >= 2x what var closes (floor 0.05) and exceeds
      the upper CI of rnd; the task holds if that is true at >= 2 of the 3 k; go if >= 2 tasks hold and dCE of the winning add-on <= +0.01.
  H2  decoder problem if cmlp closes >= 0.5 of what mlp closes and clin >= 0.5 of cmlp; information problem if mlp closes >= 2x cmlp.
  H6  stacks if klft + sens32 closes >= max(klft, sens32) + 0.05 (vs the 16k Gemma Scope base).
Every difference below the protocol noise (~0.1 in capture, catalogue S10) is a tie."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
import make_pilot as mp
from harness import dicts as Dct
from harness import metrics as M

GAP_MIN = 0.05
CAP = "capture_feat_A_along_U"
EXPS = ("P23", "P27", "P25", "P26", "P24", "P34", "P36", "P50", "P51", "P52", "P53", "P54", "P62", "P63")
B5 = ("P50", "P51", "P52", "P53", "P54", "P62", "P63")                        # batch 5: the information ladder (lin / linxh / zlin / clin / thr<p>)
LADDER = ("lin", "rlin", "plin", "linr4", "linr16", "linr64", "linr256", "linxh", "zlin", "clin", "slin", "thr0", "thr50", "thr75")
B3 = ("P34", "P36")                                      # batch 3: the review-fixed rule (wsens in the best-of, 5 random draws, fail-closed, sanity cell)
PRED = ("sens", "fis", "wsens")


def split_key(sae: str):
    base, _, addon = sae.partition("__")
    return base, addon


def closure_boot(cb: "mp.Cell", ca: "mp.Cell", n_boot: int, seed: int = 0):
    """(point, lo, hi) of (gap_base - gap_addon) / gap_base over the pairs both cells have; gap = NLDR(full_A) - NLDR(feat_A_errB)."""
    rb, ra, rf = cb.rows("feat_A_errB"), ca.rows("feat_A_errB"), cb.rows("full_A")
    common = cb.pairs.intersection(rb.index).intersection(ra.index).intersection(rf.index)
    if len(common) < 5:
        return (np.nan, np.nan, np.nan)
    pos = cb.pairs.get_indexer(common)
    Pb, Pa, Pf = mp.outs(rb.loc[common]), mp.outs(ra.loc[common]), mp.outs(rf.loc[common])
    A, B, aA, aB = cb.A.take(pos), cb.B.take(pos), cb.ansA[pos], cb.ansB[pos]

    def f(idx):
        n = lambda P: M.per_condition(P.take(idx), A.take(idx), B.take(idx), aA[idx], aB[idx])["nldr"]
        full, base, add = n(Pf), n(Pb), n(Pa)
        gap0 = full - base
        return (add - base) / gap0 if abs(gap0) >= GAP_MIN else np.nan
    pt = f(np.arange(len(common)))
    rng = np.random.default_rng(seed)
    bs = np.array([f(rng.integers(0, len(common), len(common))) for _ in range(n_boot)]) if n_boot else np.array([])
    bs = bs[np.isfinite(bs)]
    return (pt, *(np.percentile(bs, [2.5, 97.5]) if len(bs) else (np.nan, np.nan)))


def cell_rows(rec, n_boot, exp):
    """One row per cell (task, layer, base dictionary, add-on) with gap, closure, capture."""
    cells = {(m["task"], m["layer"], m["sae"]): c for m, c in mp.cells(rec)}
    cap = mp.capture_table(rec, sorted(e for e in set(rec["pp"][rec["pp"].condition == "feat_A_along_U"].estimator) if e.startswith("das")),
                           ("feat_A_along_U",), 20)
    capm = cap.groupby(["task", "layer", "sae"])[CAP].mean().to_dict() if len(cap) else {}
    capsd = cap.groupby(["task", "layer", "sae"])[CAP].std().fillna(0.0).to_dict() if len(cap) else {}
    refs = {}
    for (task, layer, sae) in cells:
        b, a = split_key(sae)
        if not a and "klft" not in b and (task, layer) not in refs:
            refs[(task, layer)] = sae
    rows = []
    for (task, layer, sae), c in cells.items():
        b, a = split_key(sae)
        full, errb = c.value("full_A"), c.value("feat_A_errB")
        row = {"exp": exp, "task": task, "layer": layer, "sae": sae, "base": b, "addon": a, "n_pairs": len(c.pairs),
               "gap": full - errb, "gap_flip": c.value("full_A", key="flip_rate") - c.value("feat_A_errB", key="flip_rate"),
               "errB_only_nldr": c.value("feat_B_errA"), "capture": capm.get((task, layer, sae), np.nan),
               "capture_sd_seed": capsd.get((task, layer, sae), np.nan)}
        if a:
            p = Dct.parse_addon(a)
            row.update(kind=p["kind"], k=p["k"], oracle=bool(p["oracle"]))
        else:
            row.update(kind="base", k=0, oracle=False)
        own = cells.get((task, layer, f"{b}"))
        ref = cells.get((task, layer, refs.get((task, layer), "")))
        row["closure_own"] = row["closure_own_lo"] = row["closure_own_hi"] = np.nan
        row["closure_ref"] = row["closure_ref_lo"] = row["closure_ref_hi"] = np.nan
        if a and own is not None:
            row["closure_own"], row["closure_own_lo"], row["closure_own_hi"] = closure_boot(own, c, n_boot)
        if a and ref is not None:
            row["closure_ref"], row["closure_ref_lo"], row["closure_ref_hi"] = closure_boot(ref, c, n_boot)
        rows.append(row)
    t = pd.DataFrame(rows)
    if len(t):
        bc = t[t.addon == ""].set_index(["task", "layer", "sae"]).capture
        t["dcapture"] = [r.capture - bc.get((r.task, r.layer, r.base), np.nan) if r.addon else np.nan for r in t.itertuples()]
    return t


def join_fidelity(t: pd.DataFrame, pf: pd.DataFrame) -> pd.DataFrame:
    if pf is None or not len(pf) or not len(t):
        return t
    cols = [c for c in ("ce_delta", "fvu", "eps_over_x", "l0", "splice_over_noise", "recovered_mean") if c in pf]
    f = pf.rename(columns={"dict": "sae"})[["sae"] + cols].drop_duplicates("sae")
    t = t.merge(f, on="sae", how="left")
    b = f.rename(columns={c: f"{c}_base" for c in cols}).rename(columns={"sae": "base"})
    t = t.merge(b, on="base", how="left")
    for c in ("ce_delta", "fvu", "splice_over_noise"):
        if c in cols:
            t[f"d_{c}"] = np.where(t.addon != "", t[c] - t[f"{c}_base"], np.nan)
    return t


def h1_rule(t: pd.DataFrame, ks, need_k, require_ce: bool = False):
    """Per (task, layer) with a stable gap: does a predicted sens / fis beat var and rnd at >= need_k of the k values? -> (rows, verdict)."""
    rows, holds = [], 0
    stable = 0
    for (task, layer), g in t[(t.addon != "") & ~t.oracle].groupby(["task", "layer"]):
        base_gap = t[(t.task == task) & (t.layer == layer) & (t.addon == "")].gap
        if not len(base_gap) or base_gap.min() < GAP_MIN:
            rows.append({"task": task, "layer": layer, "stable_gap": False, "holds": False, "passes": 0})
            continue
        stable += 1
        passes, dce = 0, []
        for k in ks:
            gk = g[g.k == k]
            c = lambda kind, col="closure_ref": gk[gk.kind == kind][col].max() if (gk.kind == kind).any() else np.nan
            best = max([x for x in (c(k_) for k_ in PRED) if np.isfinite(x)] or [np.nan])
            var, rnd_hi = c("var"), c("rnd", "closure_ref_hi")
            ok = np.isfinite(best) and best >= 2 * max(var if np.isfinite(var) else 0.0, 0.05) and (not np.isfinite(rnd_hi) or best > rnd_hi)
            passes += int(ok)
            if ok and "d_ce_delta" in gk:
                dce.append(float(gk[gk.kind.isin(PRED)].d_ce_delta.min()))
            elif ok and require_ce:
                dce.append(np.nan)                       # fail closed: a win without its CE cost is not a go
        h = passes >= need_k and (not dce or (all(np.isfinite(dce)) and min(dce) <= 0.01))
        holds += int(h)
        rows.append({"task": task, "layer": layer, "stable_gap": True, "passes": passes, "holds": bool(h)})
    verdict = "UNCLEAR (fewer than 2 (task, layer) cells have a stable gap)" if stable < 2 else \
        ("GO" if holds >= 2 else "NO-GO")
    return pd.DataFrame(rows), f"{verdict} ({holds} of {stable} stable cells hold)"


def sanity_check(t: pd.DataFrame):
    """The k = d oracle (ovar<d>) projects the true error on the whole space: it must close the gap (~1). Returns [(task, layer, closure, ok)];
    a failure means the closure machinery (not the science) is broken and every other number of the experiment is suspect."""
    out = []
    for (task, layer), g in t[(t.addon != "") & t.oracle & (t.kind == "var")].groupby(["task", "layer"]):
        if not (g.k >= g.k.max()).any() or g.k.max() < 512:
            continue
        r = g[g.k == g.k.max()].iloc[0]
        out.append((task, layer, float(r.closure_ref), bool(np.isfinite(r.closure_ref) and r.closure_ref >= 0.9)))
    return out


def gain_rows(t: pd.DataFrame):
    """Closure and capture change of the scalar gain add-on per cell (P34/P36)."""
    g = t[t.addon.isin(["gain", "gaind"])]
    return [(r.task, r.layer, r.addon, float(r.closure_ref), float(r.dcapture)) for r in g.itertuples()]


def ladder(t: pd.DataFrame):
    """Information ladder, one row per (task, layer, base dictionary): capture change (dcapture) and closure of each add-on of LADDER.
    zlin (ridge on ALL pre-activations) is an affine function of x, hence algebraically lin: it is reported as an identity check (|zlin - lin| <= 0.05), NOT as a rung.
    Verdict per row (docs/NEXT_BATCH5_PLAN.md, corrected after batch 5):
      M     the null rlin (a random map of lin's size) moves capture by >= 0.05 although lin / slin works: lin's effect is mechanical
      C     calibration: a function of the reconstruction repairs it (linxh >= 0.15)
      Z     the information is in the SUB-threshold part: slin >= 0.15 and >= half of lin (needs the slin rung; thr<p> decodes are NOT used: at L13 they add hundreds of latents, CE +7 nats)
      X     information in x, absent from the codes and the reconstruction: lin >= 0.15 and neither linxh nor clin raises capture by more than 0.05
      X*    lin works but a reconstruction-only map also moves capture by > 0.05
      none  nothing reaches 0.15"""
    rows = []
    for (task, layer, base), g in t[t.addon != ""].groupby(["task", "layer", "base"]):
        d = {a: float(g[g.addon == a].dcapture.mean()) for a in LADDER if (g.addon == a).any()}
        c = {a: float(g[g.addon == a].closure_ref.mean()) for a in LADDER if (g.addon == a).any()}
        get = lambda a: d.get(a, np.nan)
        lin, lx, sl, cl, t50, rl, zl = get("lin"), get("linxh"), get("slin"), get("clin"), get("thr50"), get("rlin"), get("zlin")
        pl = get("plin")
        if (np.isfinite(rl) and rl >= 0.05 or np.isfinite(pl) and pl >= 0.05) and max(lin, sl if np.isfinite(sl) else 0) >= 0.15:
            v = "M"                                    # a random map or the same map on another token's x also moves capture: lin's effect is not about THIS token's x
        elif lx >= 0.15:
            v = "C"
        elif np.isfinite(sl) and sl >= 0.15 and sl >= 0.5 * lin:
            v = "Z"
        elif lin >= 0.15 and not (lx > 0.05 or cl > 0.05):
            v = "X"
        elif lin >= 0.15:
            v = "X*"
        else:
            v = "none"
        rk = [(int(a[4:]), get(a)) for a in LADDER if a.startswith("linr") and np.isfinite(get(a))]
        rank50 = next((k_ for k_, v_ in sorted(rk) if lin > 0 and v_ >= 0.5 * lin), np.nan)       # smallest tested rank that recovers half of lin's capture gain
        rows.append({"task": task, "layer": layer, "base": base, "rank50": rank50, **{f"d_{a}": d.get(a, np.nan) for a in LADDER}, **{f"clo_{a}": c.get(a, np.nan) for a in LADDER},
                     "zlin_equals_lin": bool(np.isfinite(zl) and abs(zl - lin) <= 0.05), "verdict": v})
    return pd.DataFrame(rows)


def h2_verdict(t: pd.DataFrame):
    out = []
    for (task, layer), g in t[(t.exp == "P27") & (t.addon != "") & ~t.sae.str.contains("klft")].groupby(["task", "layer"]):
        v = {a: float(g[g.addon == a].closure_ref.iloc[0]) for a in ("clin", "mlp1024", "cmlp1024", "lin", "sens32") if (g.addon == a).any()}
        if not {"clin", "mlp1024", "cmlp1024"} <= set(v) or any(not np.isfinite(v[x]) for x in ("clin", "mlp1024", "cmlp1024")):
            out.append((task, v, "gap too small or missing"))
            continue
        m, cm, cl = v["mlp1024"], v["cmlp1024"], v["clin"]
        kind = "decoder problem (the codes hold it, a refit decoder recovers it)" if cm >= 0.5 * m and cl >= 0.5 * cm and m > 0.1 else \
            "information problem (x holds more than the codes)" if m >= 2 * max(cm, 0.05) and m > 0.1 else "mixed / none recovered"
        out.append((task, v, kind))
    return out


def h6_verdict(t: pd.DataFrame):
    """Per (task, layer) of P27: (task, klft closure, sens32 closure, klft + sens32 closure, stacks?); closures vs the Gemma Scope 16k base."""
    out = []
    for (task, layer), g in t[t.exp == "P27"].groupby(["task", "layer"]):
        kl = g.sae.str.contains("klft")
        base, klb = g[(g.addon == "") & ~kl], g[(g.addon == "") & kl]
        sens, klsens = g[(g.addon == "sens32") & ~kl], g[(g.addon == "sens32") & kl]
        if min(len(base), len(klb), len(sens), len(klsens)) == 0 or base.gap.iloc[0] < GAP_MIN:
            continue
        kl_closure = float((base.gap.iloc[0] - klb.gap.iloc[0]) / base.gap.iloc[0])
        s_, ks_ = float(sens.closure_ref.iloc[0]), float(klsens.closure_ref.iloc[0])
        out.append((task, kl_closure, s_, ks_, bool(ks_ >= max(kl_closure, s_) + 0.05)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default="analysis/batch2_repair")
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    runs = mp.load_runs(Path(a.runs))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pf = {}
    for rec in runs.get("PF", []):
        f = rec["dir"] / "fidelity.csv"
        if f.exists():
            cid = rec["manifest"]["config"].get("identity", {}).get("config")
            pf[cid] = pd.concat([pf[cid], pd.read_csv(f)]) if cid in pf else pd.read_csv(f)
    report = ["# Batch-2 repair (exploratory, post hoc; scripts/make_repair.py)", "",
              f"closure = share of the feature-only gap removed (NaN when the base gap < {GAP_MIN}); oracle = the true error projected on the subspace; "
              "sens / fis / var / rnd = the generic-text Fisher-weighted / Fisher / variance / random subspace with a linear predictor.", ""]
    tables = {}
    for exp in EXPS:
        if exp not in runs:
            report += [f"## {exp}: no complete run", ""]
            continue
        try:
            t = join_fidelity(cell_rows(runs[exp], a.boot, exp), pf.get(exp))
        except Exception as ex:  # noqa: BLE001 - one experiment's failure must not hide the others
            report += [f"## {exp}: analysis failed ({type(ex).__name__}: {ex})", ""]
            continue
        tables[exp] = t
        t.to_csv(out / f"repair_cells_{exp}.csv", index=False)
        cu = t[t.addon != ""].groupby(["exp", "task", "layer", "base", "kind", "oracle", "k"]).agg(
            closure=("closure_ref", "mean"), lo=("closure_ref_lo", "mean"), hi=("closure_ref_hi", "mean"),
            capture=("capture", "mean"), dcapture=("dcapture", "mean")).reset_index()
        if "d_ce_delta" in t:
            cu = cu.merge(t[t.addon != ""][["task", "layer", "base", "kind", "oracle", "k", "d_ce_delta"]].groupby(
                ["task", "layer", "base", "kind", "oracle", "k"]).d_ce_delta.mean().reset_index(), on=["task", "layer", "base", "kind", "oracle", "k"], how="left")
        cu.to_csv(out / f"repair_curves_{exp}.csv", index=False)
        report += [f"## {exp}", f"{len(t)} cells; base gaps: " + ", ".join(
            f"{r.task} L{r.layer} {r.gap:.3f}" for r in t[t.addon == ""].sort_values(["task", "layer"]).itertuples()), ""]
        if exp in B5:
            lt = ladder(t)
            lt.to_csv(out / f"ladder_{exp}.csv", index=False)
            vc = lt.verdict.value_counts().to_dict() if len(lt) else {}
            report += [f"- **Information ladder on {exp}** (verdicts per (task, layer, dictionary): X = information in x, Z = sub-threshold pre-activations, C = calibration, none): {vc}", "",
                       "  capture change (dcapture) by add-on:", "  ```", *("  " + ln for ln in lt.set_index(["task", "layer"])[[c for c in lt if c.startswith("d_")] + ["verdict"]].round(2).to_string().splitlines()), "  ```", ""]
        if exp in B3:
            rows, verdict = h1_rule(t, (32,), 1, require_ce=True)
            report += [f"- **H1 rule on {exp}** (k = 32; best of sens / fis / wsens vs var and the max upper CI over the five random draws; fail-closed on a missing CE cost): {verdict}"]
            for r in rows.itertuples():
                report.append(f"  - {r.task} L{r.layer}: " + ("gap too small" if not r.stable_gap else f"passes {r.passes} -> {'holds' if r.holds else 'does not hold'}"))
            for task, layer, cl, ok in sanity_check(t):
                report.append(f"  - SANITY k=d oracle {task} L{layer}: closure {cl:.2f} -> {'ok' if ok else 'FAILED: the closure machinery is broken, distrust this experiment'}")
            for task, layer, a_, cl, dc in gain_rows(t):
                report.append(f"  - {a_} {task} L{layer}: closure {cl:.2f}, dcapture {dc:+.2f}")
            sub = cu[cu.k.isin((8, 32)) & ~cu.oracle] if len(cu) else cu
            if len(sub):
                piv = sub.pivot_table(index=["task", "layer", "k"], columns="kind", values="closure").round(2)
                report += ["", "  closure (predicted) by kind:", "  ```", *("  " + ln for ln in piv.to_string().splitlines()), "  ```"]
            report.append("")
        if exp in ("P23", "P24", "P25", "P26"):
            ks = (2, 8, 32) if exp == "P23" else (8, 32) if exp in ("P24", "P26") else (32,)
            rows, verdict = h1_rule(t, ks, 2 if exp == "P23" else 1)
            report += [f"- **H1 rule on {exp}** (k = {', '.join(map(str, ks))}): {verdict}"]
            for r in rows.itertuples():
                report.append(f"  - {r.task} L{r.layer}: " + ("gap too small" if not r.stable_gap else f"passes at {r.passes} k -> {'holds' if r.holds else 'does not hold'}"))
            sub = cu[~cu.oracle & cu.k.isin(ks)] if len(cu) else cu
            if len(sub):
                piv = sub.pivot_table(index=["task", "layer", "k"], columns="kind", values="closure").round(2)
                report += ["", "  closure (predicted) by kind:", "  ```", *("  " + ln for ln in piv.to_string().splitlines()), "  ```"]
            orc = cu[cu.oracle & cu.k.isin(ks)] if len(cu) else cu
            if len(orc):
                piv = orc.pivot_table(index=["task", "layer", "k"], columns="kind", values="closure").round(2)
                report += ["  closure (oracle projection of the true error) by kind:", "  ```", *("  " + ln for ln in piv.to_string().splitlines()), "  ```"]
            report.append("")
        if exp == "P27":
            report.append("- **H2 (decoder vs information)**")
            for task, v, kind in h2_verdict(t):
                report.append(f"  - {task}: " + ", ".join(f"{k} {x:.2f}" for k, x in v.items()) + f" -> {kind}")
            report.append("- **H6 (stacking with KL+MSE fine-tuning)**")
            for task, kl, s, kls, ok in h6_verdict(t):
                report.append(f"  - {task}: klft closes {kl:.2f}, sens32 {s:.2f}, klft + sens32 {kls:.2f} -> {'stacks' if ok else 'klft absorbs it / no gain'}")
            report.append("")
    (out / "REPAIR.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
