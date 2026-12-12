#!/usr/bin/env python
"""Does a label-free dictionary statistic locate the capture deficit?  P68 (Gemma 3, 26 layers) / P69 (Gemma 2, 12 layers) threshold statistics
(analysis/batch7/ts11/*.csv, from generic text only) against the atlas capture (paper_artifacts/tables/T01_atlas.csv, task-mean per layer).
Reports raw and depth-detrended Spearman correlations with layer-block bootstrap intervals, leave-one-block-out, and an out-of-model transfer test.
  python analysis/batch7/locator.py"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
rng = np.random.default_rng(0)
A = pd.read_csv("paper_artifacts/tables/T01_atlas.csv")
S = {"g3": pd.read_csv("analysis/batch7/ts11/P68_g3_threshold_stats.csv"), "g2": pd.read_csv("analysis/batch7/ts11/P69_g2_threshold_stats.csv")}
cap = {"g3": A[(A.model == "gemma3-1b") & (A.dictionary == "small L0")].groupby("layer").capture.mean(),
       "g2": A[(A.model == "gemma2-2b") & (A.dictionary == "16k")].groupby("layer").capture.mean()}
feats = ["alpha_isot", "alpha_iso", "l0", "sub_pos", "sub_ratio", "near_frac", "sub_energy", "mirror", "jump_mean"]
out = []
D = {}
for m in ("g3", "g2"):
    s = S[m].set_index("layer")
    d = pd.DataFrame({"deficit": 1 - cap[m]}).join(s[[f for f in feats if f in s.columns]], how="inner").reset_index()
    D[m] = d
    d.to_csv(f"analysis/batch7/ts11/locator_{m}.csv", index=False)

def sp(x, y): return spearmanr(x, y)[0]
def detrend(d, col):
    """residual of col and deficit after a smooth (quadratic) depth trend"""
    X = np.vander(d.layer.values.astype(float) / d.layer.max(), 3)
    r = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
    return r(d[col].values), r(d.deficit.values)
def block_boot(d, f, nb=4, B=2000):
    """layer-block bootstrap (contiguous blocks of layers)"""
    L = d.layer.values; edges = np.array_split(np.arange(len(d)), nb); vals = []
    for _ in range(B):
        idx = np.concatenate([edges[i] for i in rng.integers(0, nb, nb)])
        try: vals.append(f(d.iloc[idx]))
        except Exception: pass
    vals = np.array([v for v in vals if np.isfinite(v)])
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5)
print("layers:", {m: len(D[m]) for m in D})
for m in ("g3", "g2"):
    d = D[m]
    for f in [c for c in feats if c in d.columns]:
        raw = sp(d[f], d.deficit)
        a, b = detrend(d, f); det = sp(a, b)
        lo, hi = block_boot(d, lambda x: sp(x[f], x.deficit))
        dlo, dhi = block_boot(d, lambda x: sp(*detrend(x, f)))
        out.append(dict(model=m, stat=f, n=len(d), rho_raw=raw, raw_lo=lo, raw_hi=hi, rho_detrended=det, det_lo=dlo, det_hi=dhi))
R = pd.DataFrame(out); R.to_csv("analysis/batch7/ts11/locator_correlations.csv", index=False)
pd.set_option("display.width", 200); print(R.round(2).to_string(index=False))
# transfer: relation deficit ~ a + b*alpha_isot fitted on one model, applied to the other
for tr, te in (("g3", "g2"), ("g2", "g3")):
    x, y = D[tr].alpha_isot.values, D[tr].deficit.values
    b, a = np.polyfit(x, y, 1)
    pred = a + b * D[te].alpha_isot.values
    r = sp(pred, D[te].deficit); rmse = np.sqrt(np.mean((pred - D[te].deficit) ** 2))
    print(f"fit on {tr} (deficit = {a:.2f} + {b:.2f} alpha) -> {te}: spearman {r:.2f}, rmse {rmse:.3f}, mean deficit {D[te].deficit.mean():.3f}, pred mean {pred.mean():.3f}")
for m in ("g3", "g2"):
    d = D[m]; print(m, "alpha_isot range", round(d.alpha_isot.min(), 2), round(d.alpha_isot.max(), 2), "deficit range", round(d.deficit.min(), 2), round(d.deficit.max(), 2),
                    "argmax alpha layer", int(d.layer[d.alpha_isot.idxmin()]), "argmax deficit layer", int(d.layer[d.deficit.idxmax()]))

# circular-shift permutation test (keeps the autocorrelation of both series): p-value of |rho| for raw and detrended correlations
print("\ncircular-shift permutation p-values (two-sided); 9 statistics x 2 models, no multiplicity correction")
rows = []
for m in ("g3", "g2"):
    d = D[m]; n = len(d)
    for f in [c for c in feats if c in d.columns]:
        a, b = detrend(d, f)
        raw0, det0 = sp(d[f], d.deficit), sp(a, b)
        pr = pd_ = 0
        for k in range(1, n):
            y = np.roll(d.deficit.values, k)
            pr += abs(sp(d[f].values, y)) >= abs(raw0)
            aa, bb = detrend(d.assign(deficit=y), f)
            pd_ += abs(sp(aa, bb)) >= abs(det0)
        rows.append(dict(model=m, stat=f, rho_raw=raw0, p_raw=(pr + 1) / n, rho_det=det0, p_det=(pd_ + 1) / n))
P = pd.DataFrame(rows); P.to_csv("analysis/batch7/ts11/locator_permutation.csv", index=False); print(P.round(3).to_string(index=False))
