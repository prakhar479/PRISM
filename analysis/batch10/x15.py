#!/usr/bin/env python
"""Batch 11 readings: trained steering (P88 Gemma 3, P89 Gemma 2) next to the mean-difference vector, directly and through the dictionary.
usage: python x15.py <runs dir> <out dir> [P88 P89]   (also works on P80/P81, which only have the mean-difference variant).
Per cell and dose c: flips of the true steer (steer_x<c> / opt_steer_x<c>), of the feature-routed one (feat_*), logit effect vs clean B. Readings of docs/NEXT_BATCH10_PLAN.md (batch 11)."""
import glob, sys
import numpy as np, pandas as pd
R, OUT = sys.argv[1], sys.argv[2]
EXPS = sys.argv[3:] or ["P88", "P89"]
rng = np.random.default_rng(0)
VAR = {"mean-diff": ("steer_x", "feat_steer_x"), "trained": ("opt_steer_x", "feat_opt_steer_x")}

def load(exp):
    fs = glob.glob(f"{R}/{exp}/*/per_pair.parquet")
    if not fs:
        return None
    d = pd.read_parquet(fs[0], columns=["pair_id", "task", "layer", "sae", "condition", "estimator", "logit_A", "logit_B", "f_pilot"])
    d = d[d.f_pilot.astype(bool)].copy(); d["D"] = d.logit_A - d.logit_B
    d["add"] = d.sae.str.split("__").str[1].fillna("none"); return d

def pd_(g, cond):
    x = g[g.condition == cond]
    return None if x.empty else x.groupby("pair_id").D.mean()

rows = []
for exp in EXPS:
    d = load(exp)
    if d is None:
        print("no data for", exp); continue
    for (task, layer, add), g in d.groupby(["task", "layer", "add"]):
        cb = pd_(g, "clean_B")
        if cb is None:
            continue
        for var, (t_pre, f_pre) in VAR.items():
            for c in (0.25, 0.5, 1, 2, 4):
                ts, fs = pd_(g, f"{t_pre}{c:g}"), pd_(g, f"{f_pre}{c:g}")
                if ts is None or fs is None:
                    continue
                ids = cb.index; et, ef = (ts.reindex(ids) - cb).values, (fs.reindex(ids) - cb).values
                rows.append(dict(exp=exp, task=task, layer=layer, add=add, var=var, c=c, n=len(ids), eff_true=np.nanmean(et), eff_feat=np.nanmean(ef),
                                 flip_true=float((ts.reindex(ids) > 0).mean()), flip_feat=float((fs.reindex(ids) > 0).mean()), flip_base=float((cb > 0).mean())))
T = pd.DataFrame(rows); T.to_csv(f"{OUT}/steer_opt_cells.csv", index=False)
if T.empty:
    sys.exit("no steering rows")
def boot(v, f=np.mean, B=3000):
    v = np.asarray(v, float); i = rng.integers(0, len(v), (B, len(v))); return f(v), tuple(np.percentile([f(r) for r in v[i]], [2.5, 97.5]))
print("== which tasks does each vector steer? (responsive cell: true flips - clean flips >= 0.30 at c=1, base dictionary rows)")
b = T[(T["add"] == "none") & (T.c == 1)].copy(); b["resp"] = (b.flip_true - b.flip_base) >= 0.30
for var, g in b.groupby("var"):
    print(f"{var}: responsive cells {int(g.resp.sum())}/{len(g)}; tasks {sorted(g[g.resp].task.unique())}; all tasks {sorted(g.task.unique())}")
print("\n== pooled over responsive cells of each variant, c=1 (flips true / dictionary alone / input ridge / scalar skip; logit ratio)")
for var, g in b.groupby("var"):
    keys = g[g.resp][["exp", "task", "layer"]].drop_duplicates()
    if keys.empty:
        print(var, "no responsive cell"); continue
    out = {}
    for ad in ("none", "lin", "isot"):
        s = T[(T["var"] == var) & (T.c == 1) & (T["add"] == ad)].merge(keys, on=["exp", "task", "layer"])
        out[ad] = (s.flip_true.mean(), s.flip_feat.mean(), s.eff_feat.sum() / s.eff_true.sum(), len(s))
    print(f"{var}: n={out['none'][3]} cells; true flips {out['none'][0]:.2f}; routed flips: dict {out['none'][1]:.2f}, ridge {out['lin'][1]:.2f}, skip {out['isot'][1]:.2f}; "
          f"ratio of effects: dict {out['none'][2]:.2f}, ridge {out['lin'][2]:.2f}, skip {out['isot'][2]:.2f}")
    per = g[g.resp].merge(T[(T["var"] == var) & (T.c == 1) & (T["add"] == "none")][["exp", "task", "layer"]], on=["exp", "task", "layer"])
    print(f"   share of responsive cells where the dictionary alone flips <= half of true: {float((per.flip_feat <= 0.5 * per.flip_true).mean()):.2f} ({len(per)} cells)")
print("\n== dose response (responsive trained cells), mean flips by c: true / dict / ridge / skip")
for var, g in b.groupby("var"):
    keys = g[g.resp][["exp", "task", "layer"]].drop_duplicates()
    for c in (0.25, 0.5, 1, 2, 4):
        row = []
        for ad in ("none", "lin", "isot"):
            s = T[(T["var"] == var) & (T.c == c) & (T["add"] == ad)].merge(keys, on=["exp", "task", "layer"])
            row.append(s.flip_feat.mean()); tr = s.flip_true.mean()
        print(f"{var} c={c:g}: {tr:.2f} / {row[0]:.2f} / {row[1]:.2f} / {row[2]:.2f}")
