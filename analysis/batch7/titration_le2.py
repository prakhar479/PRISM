"""Titration restricted to the monotone range p <= 2 (POST HOC: the pre-registered rule used p = 0.25 vs 4, but the true write-back itself is non-monotone beyond p ~ 2),
logit-difference capture AND flip capture, pair bootstrap per cell, layer-cluster bootstrap per model.  python titration_le2.py <runs dir> <out dir>"""
import sys, glob
import numpy as np, pandas as pd
R, OUT = sys.argv[1], sys.argv[2]
PS = [25, 50, 100, 200]
nm = lambda pre, p: (("feat_A_along_U" if p == 100 else f"feat_A_tit_s{p}") if pre else ("full_along_U" if p == 100 else f"full_along_U_s{p}"))
rng = np.random.default_rng(0)
rows = []
for exp, model in (("P66", "g3"), ("P67", "g2")):
    d = pd.read_parquet(glob.glob(f"{R}/{exp}/*/per_pair.parquet")[0], columns=["pair_id", "task", "layer", "condition", "estimator", "logit_A", "logit_B", "top1_id", "ans_A_id", "ans_B_id", "f_pilot"])
    d = d[d.f_pilot.astype(bool)].copy(); d["D"] = d.logit_A - d.logit_B; d["flipA"] = (d.top1_id == d.ans_A_id).astype(float)
    for (task, layer), g in d.groupby(["task", "layer"]):
        cb = g[g.condition == "clean_B"].drop_duplicates("pair_id").set_index("pair_id")
        ids = cb.index
        E, F = {}, {}
        for pre in (True, False):
            for p in PS:
                x = g[(g.condition == nm(pre, p)) & g.estimator.str.startswith("das8")]
                E[(pre, p)] = x.groupby(["estimator", "pair_id"]).D.mean().unstack(0).reindex(ids).sub(cb.D, axis=0).values    # [pairs, seeds]
                F[(pre, p)] = x.groupby(["estimator", "pair_id"]).flipA.mean().unstack(0).reindex(ids).values
        n = len(ids)
        def curves(idx):
            cap = [np.mean(E[(True, p)][idx].mean(0) / E[(False, p)][idx].mean(0)) for p in PS]
            flp = [np.mean(F[(True, p)][idx].mean(0) / np.maximum(F[(False, p)][idx].mean(0), 1e-9)) for p in PS]
            return np.array(cap), np.array(flp)
        c0, f0 = curves(np.arange(n))
        bs = [curves(rng.integers(0, n, n)) for _ in range(300)]
        bc = np.stack([b[0] for b in bs]); bf = np.stack([b[1] for b in bs])
        r = dict(model=model, task=task, layer=int(layer), n=n)
        for i, p in enumerate(PS):
            r[f"cap_{p}"] = c0[i]; r[f"flip_{p}"] = f0[i]
        r["rise2"] = c0[3] - c0[0]; lo, hi = np.percentile(bc[:, 3] - bc[:, 0], [2.5, 97.5]); r["rise2_lo"], r["rise2_hi"] = lo, hi
        r["frise2"] = f0[3] - f0[0]
        rows.append(r)
t = pd.DataFrame(rows); t.to_csv(f"{OUT}/titration_le2_cells.csv", index=False)
pd.set_option("display.width", 250)
print(t.round(2).to_string(index=False))
# layer-cluster summary per model: mean cap(p) over cells; rise2; dip vs clean contrast (g3: dip L13/15/17, clean L9/L11 (L22 is excluded: true write-back explodes beyond p~2 there))
def clus(df, f, B=2000):
    Ls = sorted(df.layer.unique()); vals = []
    for _ in range(B):
        pick = rng.choice(Ls, len(Ls)); vals.append(f(pd.concat([df[df.layer == L] for L in pick])))
    return f(df), np.percentile(vals, [2.5, 97.5])
for m in ("g3", "g2"):
    s = t[t.model == m]
    for col in ("cap_25", "cap_50", "cap_100", "cap_200", "rise2", "flip_25", "flip_100", "flip_200", "frise2"):
        p, ci = clus(s, lambda x, c=col: x[c].mean())
        print(m, col, f"{p:.3f} [{ci[0]:.3f},{ci[1]:.3f}]  (layers {sorted(s.layer.unique())})")
g = t[t.model == "g3"]
dip, cl = g[g.layer.isin([13, 15, 17])], g[g.layer.isin([9, 11])]
print("g3 rise2 dip", dip.rise2.mean().round(3), "clean(L9,11)", cl.rise2.mean().round(3), "diff", (dip.rise2.mean() - cl.rise2.mean()).round(3))
print("g3 cap_100 dip", dip.cap_100.mean().round(3), "clean", cl.cap_100.mean().round(3), "| cap_25 dip", dip.cap_25.mean().round(3), "clean", cl.cap_25.mean().round(3), "| cap_200 dip", dip.cap_200.mean().round(3), "clean", cl.cap_200.mean().round(3))
