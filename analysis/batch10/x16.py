#!/usr/bin/env python
"""Batch 10, second data drop (results/b2-x14-server-run-b11-3): natural tasks (P82/P83, reading 2), TopK training seeds (P84, reading 6),
along-U gain (TS stein_along_u, reading 4), replication of P78-P81 (two independent runs each). usage: python x16.py <runs dir> <out dir>
Capture = mean over the DAS seeds of (mean feature effect / mean true effect), as analysis/batch7/titration_le2.py; rise2 = capture(2) - capture(1/4)."""
import sys, glob, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
R, OUT = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(0)
pd.set_option("display.width", 250)
PS = [25, 50, 100, 200]
NM = lambda feat, p: (("feat_A_along_U" if p == 100 else f"feat_A_tit_s{p}") if feat else ("full_along_U" if p == 100 else f"full_along_U_s{p}"))
COLS = ["pair_id", "task", "layer", "sae", "condition", "estimator", "logit_A", "logit_B", "top1_id", "ans_A_id", "f_pilot"]

def load(path):
    d = pd.read_parquet(path, columns=COLS); d = d[d.f_pilot.astype(bool)].copy()
    d["D"] = d.logit_A - d.logit_B; d["flipA"] = (d.top1_id == d.ans_A_id).astype(float); return d

def path(exp, h=None):
    fs = sorted(glob.glob(f"{R}/{exp}/{h or '*'}*/per_pair.parquet")); assert len(fs) == 1, (exp, h, fs); return fs[0]

def cell(g):
    cb = g[g.condition == "clean_B"].drop_duplicates("pair_id").set_index("pair_id"); ids = cb.index
    E, F = {}, {}
    for feat in (True, False):
        for p in PS:
            x = g[(g.condition == NM(feat, p)) & g.estimator.str.startswith("das8")]
            E[(feat, p)] = x.groupby(["estimator", "pair_id"]).D.mean().unstack(0).reindex(ids).sub(cb.D, axis=0).values
            F[(feat, p)] = x.groupby(["estimator", "pair_id"]).flipA.mean().unstack(0).reindex(ids).values
    fa = g[g.condition == "full_A"].groupby("pair_id").D.mean().reindex(ids).values
    return E, F, cb.D.values, fa, len(ids)

def cap(E, idx): return np.array([np.mean(E[(True, p)][idx].mean(0) / E[(False, p)][idx].mean(0)) for p in PS])

def cells(d, B=500):
    rows = []
    for (task, layer, sae), g in d.groupby(["task", "layer", "sae"]):
        E, F, cbv, fa, n = cell(g)
        c = cap(E, np.arange(n)); bs = np.stack([cap(E, rng.integers(0, n, n)) for _ in range(B)])
        base, add = (sae.split("__") + ["none"])[:2]
        r = dict(task=task, layer=int(layer), sae=base, add=add, n=n)
        for i, p in enumerate(PS):
            r[f"cap_{p}"] = c[i]; r[f"eff_{p}"] = np.mean(E[(False, p)]); r[f"flip_true_{p}"] = np.mean(F[(False, p)]); r[f"flip_feat_{p}"] = np.mean(F[(True, p)])
        r["rise2"] = c[3] - c[0]; r["rise2_lo"], r["rise2_hi"] = np.percentile(bs[:, 3] - bs[:, 0], [2.5, 97.5])
        r["share_U"] = np.mean(E[(False, 100)]) / np.mean(fa - cbv)
        rows.append(r)
    return pd.DataFrame(rows)

def clus(df, col, B=3000):
    Ls = sorted(df.layer.unique()); v = [np.mean(np.concatenate([df[df.layer == L][col].values for L in rng.choice(Ls, len(Ls))])) for _ in range(B)]
    return df[col].mean(), np.percentile(v, [2.5, 97.5])

# ---------------- natural tasks
N = pd.concat([cells(load(path(e))).assign(model=m) for e, m in (("P82", "gemma2"), ("P83", "gemma3"))]); N.to_csv(f"{OUT}/natural_cells.csv", index=False)
print("== NATURAL TASKS: per cell, dictionary alone")
print(N[N["add"] == "none"][["model", "task", "layer", "share_U", "eff_25", "eff_100", "eff_200", "cap_25", "cap_50", "cap_100", "cap_200", "rise2", "rise2_lo", "rise2_hi"]].round(2).to_string(index=False))
print("\n-- task means (layer-cluster 95% CI), reading 2: rise2 > 0 with CI excluding 0 on BOTH tasks")
for (m, t, ad), g in N.groupby(["model", "task", "add"]):
    out = []
    for col in ("cap_25", "cap_100", "cap_200", "rise2"):
        v, ci = clus(g, col); out.append(f"{col} {v:.2f} [{ci[0]:.2f},{ci[1]:.2f}]")
    print(f"{m} {t:17s} {ad:4s} " + "  ".join(out) + f"  cells rise2>0: {(g.rise2 > 0).sum()}/{len(g)}  share_U {g.share_U.mean():.2f}")
print("\n-- flips (share answering A), dictionary alone vs true write-back, means over layers")
print(N[N["add"] == "none"].groupby(["model", "task"])[[f"flip_{k}_{p}" for p in PS for k in ("true", "feat")]].mean().round(2).T.to_string())

# ---------------- TopK seeds
S = cells(load(path("P84"))); S.to_csv(f"{OUT}/seed_cells.csv", index=False)
S["kind"] = np.where(S.sae.str.contains("topkscr"), "scratch", "suite"); S["k"] = S.sae.str.extract(r"(?:_k|_l0)0?(\d+)")[0].astype(int)
S["seed"] = S.sae.str.extract(r"_s(\d)_")[0]
M = S.groupby(["kind", "k", "seed", "sae"], dropna=False)[["cap_25", "cap_100", "cap_200", "rise2"]].mean().reset_index()
print("\n== TOPK SEEDS: task-mean per dictionary"); print(M.round(3).to_string(index=False))
sp = M[M.kind == "scratch"].groupby("k")[["cap_25", "cap_100", "cap_200", "rise2"]].agg(["std", lambda x: x.max() - x.min()]); sp.columns = [f"{a}_{'sd' if b == 'std' else 'range'}" for a, b in sp.columns]
print("-- spread across the 3 scratch seeds"); print(sp.round(3).T.to_string())
A = pd.read_csv("analysis/batch8/x12/arch_cells.csv"); A = A[A.task.isin(S.task.unique())]
Am = A.groupby(["arch", "l0_nom"])[["cap25", "cap100", "cap200"]].mean().reset_index()
print("-- spread across architectures (same 3 tasks) at matched nominal L0")
for l0, g in Am.groupby("l0_nom"):
    if len(g) >= 3: print(f"L0 {l0}: n_arch {len(g)}  " + "  ".join(f"{c} sd {g[c].std():.3f} range {g[c].max() - g[c].min():.3f}" for c in ("cap25", "cap100", "cap200")))
chk = S[S.kind == "suite"].merge(A[A.arch == "topk"], left_on=["task", "k"], right_on=["task", "l0_nom"])
print(f"-- suite TopK cells vs the batch-8 run: max |diff| cap_25 {np.abs(chk.cap_25 - chk.cap25).max():.3f}, cap_100 {np.abs(chk.cap_100 - chk.cap100).max():.3f} over {len(chk)} cells")
for f in sorted(glob.glob(f"{R}/PD/topkscr*/info.json")):
    i = json.load(open(f)); print(" ", f.split("/")[-2], {k: i[k] for k in i if k in ("l0", "fvu", "ce_delta", "after", "eval", "sha256")})

# ---------------- replication of P78-P81 (two independent runs)
OLD = dict(P78="8b622ba2", P79="0484a404", P80="8bbb93cc", P81="7f31e5ce")
print("\n== REPLICATION (old run vs rerun): per cell x condition mean answer logit difference")
for e, h in OLD.items():
    fs = sorted(glob.glob(f"{R}/{e}/*/per_pair.parquet")); new = [f for f in fs if h not in f]
    a, b = load(path(e, h)), load(new[0])
    k = ["task", "layer", "sae", "condition"]
    m = pd.concat([a.groupby(k).D.mean(), b.groupby(k).D.mean()], axis=1, keys=["a", "b"]).dropna()
    d = (m.a - m.b).abs(); print(f"{e}: {len(m)} cell-conditions, median |diff| {d.median():.4f}, 99th pct {d.quantile(.99):.3f}, max {d.max():.3f} logits; corr {m.a.corr(m.b):.5f}")

# ---------------- along-U gain vs capture (reading 4)
T = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/TS/*/stein_along_u.csv")])
C = []
for e in ("P78", "P79"):
    d = load(path(e, OLD[e]))
    for (task, layer, sae), g in d.groupby(["task", "layer", "sae"]):
        cb = g[g.condition == "clean_B"].drop_duplicates("pair_id").set_index("pair_id").D
        def eff(c): return g[g.condition == c].groupby("pair_id").D.mean().reindex(cb.index) - cb
        r = dict(task=task, layer=int(layer), dict=sae, capture=eff("feat_A_along_U").mean() / eff("full_along_U").mean())
        for p in (25, 50, 200): r[f"capture_{p}"] = eff(NM(True, p)).mean() / eff(NM(False, p)).mean()
        C.append(r)
J = T.merge(pd.DataFrame(C), on=["task", "layer", "dict"]); J["model"] = np.where(J["dict"].str.contains("gs2"), "gemma3", "gemma2"); J.to_csv(f"{OUT}/gain_vs_capture.csv", index=False)
print(f"\n== ALONG-U GAIN vs capture at the natural step (reading 4: Spearman > 0.5): {len(J)} cells")
for name, g in [("all", J)] + list(J.groupby("model")):
    print(f"{name:7s} n={len(g)} " + "  ".join(f"{c} {spearmanr(g[c], g.capture).statistic:+.2f}" for c in ("stein_U", "fd_0.25", "fd_0.5", "fd_1.0", "fd_2.0", "beta_proj")))
print("at the SAME step size (fd_rho vs capture at p = rho), the reading as pre-declared:")
for name, g in [("all", J)] + list(J.groupby("model")):
    print(f"{name:7s} " + "  ".join(f"p={p/100:g} {spearmanr(g[f'fd_{p/100}' if p != 100 else 'fd_1.0'], g['capture' if p == 100 else f'capture_{p}']).statistic:+.2f}" for p in (25, 50, 100, 200)))
