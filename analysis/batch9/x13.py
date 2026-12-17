#!/usr/bin/env python
"""Batch 9 readings G1 (depth: L0 dose-response), G2 (architectures at other widths), C1 (calibration of capture) and C2 (answer-flip agreement) from per-pair data.
usage: python x13.py <runs dir with P72/ P73/ P74/ P75/ PF/> <out dir>      Readings: docs/NEXT_BATCH9_PLAN.md"""
import glob, re, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
R, OUT = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(0)
pd.set_option("display.width", 250)
PS = {25: ("feat_A_tit_s25", "full_along_U_s25"), 50: ("feat_A_tit_s50", "full_along_U_s50"), 100: ("feat_A_along_U", "full_along_U"), 200: ("feat_A_tit_s200", "full_along_U_s200")}


def load(exp):
    d = pd.read_parquet(glob.glob(f"{R}/{exp}/*/per_pair.parquet")[0], columns=["pair_id", "task", "layer", "sae", "condition", "estimator", "logit_A", "logit_B", "f_pilot"])
    d = d[d.f_pilot.astype(bool)].copy()
    d["D"] = d.logit_A - d.logit_B
    return d


def eff(g, cond, ids, cb):
    x = g[(g.condition == cond) & g.estimator.str.startswith("das8")]
    if x.empty:
        return None
    return x.groupby(["estimator", "pair_id"]).D.mean().unstack(0).reindex(ids).sub(cb, axis=0).mean(1).values


def flips(g, cond, ids):
    x = g[(g.condition == cond) & g.estimator.str.startswith("das8")]
    if x.empty:
        return np.nan
    return float((x.groupby(["estimator", "pair_id"]).D.mean().unstack(0).reindex(ids) > 0).mean(1).mean())


def cells(d, base_only=False):
    rows = []
    for (sae, task, layer), g in d.groupby(["sae", "task", "layer"]):
        cb = g[g.condition == "clean_B"].drop_duplicates("pair_id").set_index("pair_id").D
        ids, cbv = cb.index, cb.values
        r = dict(sae=sae, task=task, layer=layer, n=len(ids))
        for p, (ft, tt) in PS.items():
            ef, et = eff(g, ft, ids, cbv), eff(g, tt, ids, cbv)
            if ef is None or et is None:
                continue
            r[f"cap{p}"] = np.nanmean(ef) / np.nanmean(et)
            r[f"ft{p}"] = flips(g, ft, ids)
            r[f"tt{p}"] = flips(g, tt, ids)
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------- G1 (P73)
d = load("P73"); C = cells(d)
C["l0"] = C.sae.str.extract(r"l0(\d+)").astype(float)
C.to_csv(f"{OUT}/p73_cells.csv", index=False)
A = C.groupby(["layer", "l0"], as_index=False)[["cap25", "cap50", "cap100", "cap200"]].mean()
A["rise"] = A.cap200 - A.cap25
print("== G1: Gemma 2 16k, capture vs L0 per layer (task mean)")
ok = 0
for L, g in A.groupby("layer"):
    g = g.sort_values("l0")
    rho = spearmanr(g.l0, g.cap100)[0]
    med = g.iloc[len(g) // 2]
    print(f"L{L}: Spearman(L0, cap100)={rho:.2f}  cap100 by L0 {dict(zip(g.l0.astype(int), g.cap100.round(2)))}  rise at median L0 {med.rise:.2f}")
    ok += int(rho >= 0.8 and med.rise >= 0.10)
print(f"G1 met at {ok}/4 layers (need >= 3)")
A.to_csv(f"{OUT}/p73_summary.csv", index=False)

# ---------------- G2 (P72)
d = load("P72"); C = cells(d)
m = C.sae.str.extract(r"sb_(.+?)_(\d+k)_L12_(?:l0(\d+)|t(\d+))")
C["arch"], C["width"], C["l0"] = m[0], m[1], m[2].astype(float)
C.to_csv(f"{OUT}/p72_cells.csv", index=False)
A = C.groupby(["width", "arch", "sae", "l0"], as_index=False, dropna=False)[["cap25", "cap100", "cap200"]].mean()
A["rise"] = A.cap200 - A.cap25
print("\n== G2: architectures per width (task mean)")
print(A.round(3).to_string(index=False))
for w, g in A.groupby("width"):
    low = g.sort_values("l0").groupby("arch").head(1)
    sp = g[g.arch.isin(["topk", "batchtopk", "jumprelu", "matryoshka"])].groupby("arch").cap100.mean()
    print(f"{w}: archs {g.arch.nunique()}  cap100<0.9 at lower L0: {(low.cap100 < 0.9).sum()}/{len(low)}  rise>=0.10: {(g.groupby('arch').rise.mean() >= 0.10).sum()}/{g.arch.nunique()}  spread among topk/batchtopk/jumprelu/matryoshka {sp.max() - sp.min():.3f}")

# ---------------- C1 / C2 (P74 Gemma 3, P75 Gemma 2)
res = []
for exp in ("P74", "P75"):
    d = load(exp)
    d["base"] = d.sae.str.split("__").str[0]
    d["add"] = d.sae.str.split("__").str[1].fillna("none")
    for (task, layer), gg in d.groupby(["task", "layer"]):
        for ad, g in gg.groupby("add"):
            c = cells(g.assign(sae=ad)).iloc[0]
            res.append(dict(exp=exp, task=task, layer=layer, add=ad, **{k: c[k] for k in c.index if k[:3] in ("cap", "ft1", "tt1") or k[:2] in ("ft", "tt")}))
R_ = pd.DataFrame(res)
R_.to_csv(f"{OUT}/calibration_cells.csv", index=False)
print("\n== C1: capture within [0.85, 1.15] at every p, and mean |cap-1| over p")
caps = ["cap25", "cap50", "cap100", "cap200"]
for exp in ("P74", "P75", "both"):
    for ad in ("none", "lin", "isot"):
        g = R_[R_["add"] == ad] if exp == "both" else R_[(R_["add"] == ad) & (R_.exp == exp)]
        inb = ((g[caps] >= 0.85) & (g[caps] <= 1.15)).all(1).mean()
        dev = (g[caps] - 1).abs().mean(1).mean()
        print(f"{exp:5s} {ad:5s} cells {len(g):3d}  share in band at all p {inb:.2f}  mean|cap-1| {dev:.3f}  mean cap by p {g[caps].mean().round(3).tolist()}")
print("\n== C2: flip agreement at p=1 (feature-only flips / true flips), cells with true flips >= 10%")
for exp in ("P74", "P75", "both"):
    for ad in ("none", "lin", "isot"):
        g = R_[R_["add"] == ad] if exp == "both" else R_[(R_["add"] == ad) & (R_.exp == exp)]
        g = g[g.tt100 - 0 >= 0.10]
        ag = g.ft100 / g.tt100
        print(f"{exp:5s} {ad:5s} cells {len(g):3d}  agreement median {ag.median():.2f}  share in [0.8,1.2] {((ag >= .8) & (ag <= 1.2)).mean():.2f}")
print("\nflip rates by p (mean over cells)")
for ad in ("none", "lin", "isot"):
    g = R_[R_["add"] == ad]
    print(ad, {p: (round(g[f'ft{p}'].mean(), 3), round(g[f'tt{p}'].mean(), 3)) for p in PS})

# ---------------- cell-bootstrap intervals for the headline numbers
def boot(vals, f=np.mean, B=4000):
    v = np.asarray(vals, float); v = v[np.isfinite(v)]
    idx = rng.integers(0, len(v), (B, len(v)))
    return f(v), np.percentile(f(v[idx], axis=1) if f is np.mean else [f(x) for x in v[idx]], [2.5, 97.5])
print("\n== cell-bootstrap intervals (cells resampled; P74+P75 pooled, 30 cells)")
for ad in ("none", "lin", "isot"):
    g = R_[R_["add"] == ad]
    for p in (25, 50, 100, 200):
        m, ci = boot(g[f"cap{p}"].values); print(f"{ad:5s} cap p={p}: {m:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
    dev = (g[caps] - 1).abs().mean(1).values
    m, ci = boot(dev); print(f"{ad:5s} mean|cap-1| over p: {m:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
    gg = g[g.tt100 >= 0.10]; ag = (gg.ft100 / gg.tt100).values
    m, ci = boot(ag, np.median) if False else (np.median(ag), np.percentile([np.median(ag[rng.integers(0, len(ag), len(ag))]) for _ in range(3000)], [2.5, 97.5]))
    print(f"{ad:5s} flip agreement median {m:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] (n={len(ag)})")
