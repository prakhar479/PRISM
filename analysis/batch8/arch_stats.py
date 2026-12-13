#!/usr/bin/env python
"""Batch 8: paired contrasts between dictionaries (same pairs, pair bootstrap), dose-response vs realised L0 / FVU, pre-set rules A-E.
usage: python arch_stats.py <runs dir> <out dir (with arch_cells.csv, arch_fidelity.csv from arch.py)>"""
import sys, glob
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2]]
R, OUT = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(1)
f = glob.glob(f"{R}/P70/*/per_pair.parquet")[0]
d = pd.read_parquet(f, columns=["pair_id", "task", "sae", "condition", "estimator", "logit_A", "logit_B", "f_pilot"])
d = d[d.f_pilot.astype(bool)].copy(); d["D"] = d.logit_A - d.logit_B
d = d[d.estimator.str.startswith("das8") | (d.condition.isin(["clean_B", "clean_A"]))]

def vec(sae, task, ft, tt):
    g = d[(d.sae == sae) & (d.task == task)]
    cb = g[g.condition == "clean_B"].drop_duplicates("pair_id").set_index("pair_id").D
    out = []
    for c in (ft, tt):
        x = g[(g.condition == c) & g.estimator.str.startswith("das8")].groupby(["estimator", "pair_id"]).D.mean().unstack(0).reindex(cb.index).sub(cb, axis=0).mean(1)
        out.append(x)
    return pd.concat(out, axis=1, keys=["f", "t"])

TASKS = sorted(d.task.unique())
cache = {}
def V(sae, p):
    ft, tt = {25: ("feat_A_tit_s25", "full_along_U_s25"), 100: ("feat_A_along_U", "full_along_U"), 200: ("feat_A_tit_s200", "full_along_U_s200")}[p]
    return {t: vec(sae, t, ft, tt) for t in TASKS}
def taskmean_cap(vs, idx):
    # task-mean capture; idx = dict task -> row positions (same pair resample for the compared dictionaries)
    return np.mean([vs[t].f.values[idx[t]].mean() / vs[t].t.values[idx[t]].mean() for t in TASKS])
def contrast(a, b, p, B=1000):
    va, vb = V(a, p), V(b, p)
    n = {t: len(va[t]) for t in TASKS}
    pt = taskmean_cap(va, {t: np.arange(n[t]) for t in TASKS}) - taskmean_cap(vb, {t: np.arange(n[t]) for t in TASKS})
    bs = []
    for _ in range(B):
        idx = {t: rng.integers(0, n[t], n[t]) for t in TASKS}
        bs.append(taskmean_cap(va, idx) - taskmean_cap(vb, idx))
    return pt, np.percentile(bs, 2.5), np.percentile(bs, 97.5)
S = lambda a, l: f"L12_sb_{a}_16k_L12_l0{l}"
rows = []
def add(name, a, b, p=100):
    pt, lo, hi = contrast(a, b, p); rows.append(dict(contrast=name, p=p, diff=pt, lo=lo, hi=hi)); print(f"{name:55s} p={p:3d} {pt:+.3f} [{lo:+.3f},{hi:+.3f}]")
print("== L0 dose-response within architecture (high L0 minus low L0), natural step")
pairs = {"jumprelu": (40, 80), "batchtopk": (40, 80), "topk": (40, 80), "matryoshka": (40, 80), "gated": (51, 83), "p_anneal": (54, 83), "standard": (54, 106)}
for a, (lo_, hi_) in pairs.items(): add(f"{a}: L0 {hi_} - {lo_}", S(a, hi_), S(a, lo_))
print("== architecture at matched L0 ~40 (minus JumpReLU L0 40), natural step")
for a in ("batchtopk", "topk", "matryoshka"): add(f"{a} - jumprelu (L0 40)", S(a, 40), S("jumprelu", 40))
print("== architecture at matched L0 ~80 (minus JumpReLU L0 80)")
for a in ("batchtopk", "topk", "matryoshka"): add(f"{a} - jumprelu (L0 80)", S(a, 80), S("jumprelu", 80))
add("gated 83 - jumprelu 80", S("gated", 83), S("jumprelu", 80)); add("p_anneal 83 - jumprelu 80", S("p_anneal", 83), S("jumprelu", 80)); add("standard 106 - jumprelu 80", S("standard", 106), S("jumprelu", 80)); add("standard 54 - jumprelu 40", S("standard", 54), S("jumprelu", 40))
add("Gemma Scope 16k L82 - SAEBench jumprelu L80", "L12_16k_l082", S("jumprelu", 80))
print("== titration rise p=2 minus p=1/4, per dictionary (task-mean, paired)")
trise = []
for sae in sorted(d.sae.unique()):
    v2, v0 = V(sae, 200), V(sae, 25); n = {t: len(v2[t]) for t in TASKS}
    pt = taskmean_cap(v2, {t: np.arange(n[t]) for t in TASKS}) - taskmean_cap(v0, {t: np.arange(n[t]) for t in TASKS})
    bs = []
    for _ in range(500):
        idx = {t: rng.integers(0, n[t], n[t]) for t in TASKS}; bs.append(taskmean_cap(v2, idx) - taskmean_cap(v0, idx))
    trise.append(dict(sae=sae, rise=pt, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
T = pd.DataFrame(trise); print(T.round(3).to_string(index=False)); T.to_csv(f"{OUT}/arch_titration_rise.csv", index=False)
pd.DataFrame(rows).to_csv(f"{OUT}/arch_contrasts.csv", index=False)

print("== dose-response across dictionaries: capture vs realised L0 and FVU")
C = pd.read_csv(f"{OUT}/arch_summary.csv"); F = pd.read_csv(f"{OUT}/arch_fidelity.csv").drop_duplicates("dict")
M = C.merge(F[["dict", "fvu", "l0", "ce_delta"]].rename(columns={"dict": "sae", "l0": "l0_real"}), on="sae")
M.to_csv(f"{OUT}/arch_dose.csv", index=False)
for lab, m in (("all 15", M), ("without standard (ReLU+L1)", M[M.arch != "standard"])):
    r1 = spearmanr(m.l0_real, m.cap100); r2 = spearmanr(m.fvu, m.cap100); r3 = spearmanr(m.ce_delta, m.cap100)
    print(f"{lab}: capture~realised L0 rho={r1[0]:.2f} (p={r1[1]:.3g}); ~FVU rho={r2[0]:.2f} (p={r2[1]:.3g}); ~CE loss delta rho={r3[0]:.2f} (p={r3[1]:.3g}); n={len(m)}")
m = M[M.arch != "standard"]
X = np.c_[np.ones(len(m)), np.log(m.l0_real)]; b = np.linalg.lstsq(X, m.cap100, rcond=None)[0]; res = m.cap100 - X @ b
print(f"without standard: capture = {b[0]:.3f} + {b[1]:.3f} ln(L0); residual sd {res.std(ddof=2):.3f}, range of capture {m.cap100.min():.3f}-{m.cap100.max():.3f}")
print("capture by dictionary, sorted by realised L0:"); print(M.sort_values("l0_real")[["sae", "l0_real", "fvu", "cap100", "cap25", "cap200"]].round(3).to_string(index=False))
