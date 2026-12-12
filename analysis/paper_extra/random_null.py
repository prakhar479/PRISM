#!/usr/bin/env python
"""Random rank-8 subspace null for capture, from the stored titration runs (P66 Gemma 3, P67 Gemma 2): 5 random rank-8 subspaces per cell were
run through the same write-backs as the DAS subspaces.  usage: python random_null.py <runs dir with P66/ P67/> <out dir>"""
import sys, glob
import numpy as np, pandas as pd
R, OUT = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(0)
rows = []
for exp, model in (("P66", "g3"), ("P67", "g2")):
    d = pd.read_parquet(glob.glob(f"{R}/{exp}/*/per_pair.parquet")[0], columns=["pair_id", "task", "layer", "condition", "estimator", "seed", "logit_A", "logit_B", "f_pilot"])
    d = d[d.f_pilot.astype(bool)].copy(); d["D"] = d.logit_A - d.logit_B
    for (task, layer), g in d.groupby(["task", "layer"]):
        cb = g[g.condition == "clean_B"].drop_duplicates("pair_id").set_index("pair_id"); ids = cb.index
        def eff(cond, est):
            x = g[(g.condition == cond) & (g.estimator.str.startswith(est))]
            return x.groupby(["estimator", "seed", "pair_id"]).D.mean().unstack([0, 1]).reindex(ids).sub(cb.D, axis=0)   # pairs x subspaces
        das_f, das_t = eff("feat_A_along_U", "das8"), eff("full_along_U", "das8")
        rf, rt = eff("feat_A_along_U", "random"), eff("full_along_U", "random")
        n = len(ids)
        capd = das_f.mean(0).mean() / das_t.mean(0).mean()
        caps = rf.mean(0).values / rt.mean(0).values              # per random subspace
        bs = [(rf.values[i].mean(0) / rt.values[i].mean(0)).mean() for i in (rng.integers(0, n, n) for _ in range(300))]
        rows.append(dict(model=model, task=task, layer=int(layer), n=n, cap_das=capd, E_true_das=das_t.mean().mean(), E_true_rand=rt.mean().mean(),
                         E_feat_rand=rf.mean().mean(), cap_rand=float(np.mean(caps)), cap_rand_lo=np.percentile(bs, 2.5), cap_rand_hi=np.percentile(bs, 97.5),
                         rand_over_das=rt.mean().mean() / das_t.mean().mean()))
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/E_random_null.csv", index=False)
for m, s in df.groupby("model"):
    print(m, f"cells {len(s)}: DAS capture {s.cap_das.mean():.3f}; random-subspace capture {s.cap_rand.mean():.3f} (median {s.cap_rand.median():.3f}, "
          f"IQR [{s.cap_rand.quantile(.25):.3f}, {s.cap_rand.quantile(.75):.3f}]); true effect random/DAS {s.rand_over_das.mean():.3f} (max {s.rand_over_das.max():.3f})")
