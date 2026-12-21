#!/usr/bin/env python
"""Batch 10 readings from per-pair data: spliced setting (P78 Gemma 3, P79 Gemma 2) and steering demo (P80, P81). usage: python x14.py <runs dir> <out dir>
Splice capture = [D(feat_A_along_U_splice) - D(feat_B_zero)] / [D(full_along_U) - D(clean_B)]  (D = answer logit difference, mean over the DAS seeds);
patch capture = the usual feat_A_along_U; whole-splice effect = [D(feat_A_zero) - D(feat_B_zero)] / [D(full_A) - D(clean_B)].
Steering: effect(c) = D(steer or feat_steer) - D(clean_B); ratio = feature-routed / true; flip = share of pairs with D > 0 (the answer switches to A's)."""
import glob, sys
import numpy as np, pandas as pd
R, OUT = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(0)
pd.set_option("display.width", 250)

def load(exp):
    d = pd.read_parquet(glob.glob(f"{R}/{exp}/*/per_pair.parquet")[0], columns=["pair_id", "task", "layer", "sae", "condition", "estimator", "logit_A", "logit_B", "f_pilot"])
    d = d[d.f_pilot.astype(bool)].copy(); d["D"] = d.logit_A - d.logit_B; return d

def pairD(g, cond):
    x = g[g.condition == cond]
    if x.empty: return None
    return x.groupby("pair_id").D.mean()          # mean over DAS seeds (and the single row of non-U conditions)

def bs(v, f=np.mean, B=3000):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) == 0: return np.nan, (np.nan, np.nan)
    i = rng.integers(0, len(v), (B, len(v))); return f(v), tuple(np.percentile([f(r) for r in v[i]], [2.5, 97.5]))

# ---------------- splice
rows = []
for exp in ("P78", "P79"):
    d = load(exp)
    for (task, layer, sae), g in d.groupby(["task", "layer", "sae"]):
        P = {c: pairD(g, c) for c in ("clean_B", "full_A", "feat_A_zero", "feat_B_zero", "full_along_U", "feat_A_along_U", "feat_A_along_U_splice")}
        if any(v is None for v in P.values()): continue
        ids = P["clean_B"].index
        e = lambda a, b: np.nanmean((P[a].reindex(ids) - P[b].reindex(ids)).values)
        den = e("full_along_U", "clean_B")
        rows.append(dict(exp=exp, task=task, layer=layer, n=len(ids), patch=e("feat_A_along_U", "clean_B") / den, splice=e("feat_A_along_U_splice", "feat_B_zero") / den,
                         sae_in_loop_shift=e("feat_B_zero", "clean_B"), whole_splice=e("feat_A_zero", "feat_B_zero") / e("full_A", "clean_B"),
                         true_effect=den, base_shift_over_effect=e("feat_B_zero", "clean_B") / den))
S = pd.DataFrame(rows); S.to_csv(f"{OUT}/splice_cells.csv", index=False)
print("== SPLICE: cells", len(S), S.groupby("exp").size().to_dict())
for ex, g in list(S.groupby("exp")) + [("all", S)]:
    for c in ("patch", "splice", "whole_splice"):
        m, ci = bs(g[c]); print(f"{ex:4s} {c:13s} mean {m:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
    dd = g.splice - g.patch; m, ci = bs(dd); print(f"{ex:4s} splice - patch  {m:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]   cells with splice>patch: {(dd > 0).mean():.2f}")
print(S.groupby(["exp", "layer"])[["patch", "splice", "whole_splice", "base_shift_over_effect"]].mean().round(3).to_string())

# ---------------- steering
rows = []
for exp in ("P80", "P81"):
    d = load(exp)
    d["base"] = d.sae.str.split("__").str[0]; d["add"] = d.sae.str.split("__").str[1].fillna("none")
    for (task, layer, add), g in d.groupby(["task", "layer", "add"]):
        cb = pairD(g, "clean_B")
        if cb is None: continue
        ids = cb.index
        for c in (0.25, 0.5, 1, 2, 4):
            ts, fs = pairD(g, f"steer_x{c:g}"), pairD(g, f"feat_steer_x{c:g}")
            if ts is None or fs is None: continue
            et, ef = (ts.reindex(ids) - cb).values, (fs.reindex(ids) - cb).values
            rows.append(dict(exp=exp, task=task, layer=layer, add=add, c=c, n=len(ids), eff_true=np.nanmean(et), eff_feat=np.nanmean(ef), ratio=np.nanmean(ef) / np.nanmean(et),
                             flip_true=float((ts.reindex(ids) > 0).mean()), flip_feat=float((fs.reindex(ids) > 0).mean()), flip_base=float((cb > 0).mean())))
T = pd.DataFrame(rows); T.to_csv(f"{OUT}/steer_cells.csv", index=False)
print("\n== STEERING: cells", T.groupby(["exp"]).apply(lambda x: x.groupby(["task", "layer", "add"]).ngroups).to_dict())
print("mean ratio (feature-routed effect / true steering effect) and flip rates, by dose and readout (cells pooled)")
for ad in ("none", "lin", "isot"):
    g = T[T["add"] == ad]
    out = []
    for c, gc in g.groupby("c"):
        m, ci = bs(gc.ratio.clip(-2, 4))
        out.append(f"c={c:g}: ratio {m:.2f} [{ci[0]:.2f},{ci[1]:.2f}] flips true {gc.flip_true.mean():.2f} feat {gc.flip_feat.mean():.2f}")
    print(f"-- {ad}\n   " + "\n   ".join(out))
def dose50(g, col):
    x = g.sort_values("c"); cs, fl = x.c.values, x[col].values
    if fl.max() < 0.5 or fl.min() >= 0.5: return np.nan
    return float(np.exp(np.interp(0.5, fl, np.log(cs))))
D = T.groupby(["exp", "task", "layer", "add"]).apply(lambda g: pd.Series(dict(dose_true=dose50(g, "flip_true"), dose_feat=dose50(g, "flip_feat")))).reset_index()
D["dose_ratio"] = D.dose_feat / D.dose_true; D.to_csv(f"{OUT}/steer_dose50.csv", index=False)
print("\ndose for 50% flips, feature-routed / true (cells where both reach 50%):")
for ad in ("none", "lin", "isot"):
    g = D[D["add"] == ad].dropna(subset=["dose_ratio"]); m, ci = bs(g.dose_ratio, np.median); print(f"  {ad}: median {m:.2f} [{ci[0]:.2f},{ci[1]:.2f}] n={len(g)}")
