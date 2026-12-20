#!/usr/bin/env python
"""Gemma 3 4B (P86: Gemma Scope 2 16k small/big at layers 13/17/22; P87: 262k medium and its released seed replicate at layers 9/17/22): capture, step-size rise, replicate difference.
usage: python x14b.py <runs dir with P86/ P87/> <out dir>"""
import glob, sys
import numpy as np, pandas as pd
R, OUT = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(0)
pd.set_option("display.width", 250)
PS = {25: ("feat_A_tit_s25", "full_along_U_s25"), 50: ("feat_A_tit_s50", "full_along_U_s50"), 100: ("feat_A_along_U", "full_along_U"), 200: ("feat_A_tit_s200", "full_along_U_s200")}

def load(exp):
    d = pd.read_parquet(glob.glob(f"{R}/{exp}/*/per_pair.parquet")[0], columns=["pair_id", "task", "layer", "sae", "condition", "estimator", "logit_A", "logit_B", "f_pilot"])
    d = d[d.f_pilot.astype(bool)].copy(); d["D"] = d.logit_A - d.logit_B; return d

def eff(g, cond, ids, cb):
    x = g[(g.condition == cond) & g.estimator.str.startswith("das8")]
    return None if x.empty else x.groupby(["estimator", "pair_id"]).D.mean().unstack(0).reindex(ids).sub(cb, axis=0).mean(1).values

def cells(d):
    rows = []
    for (sae, task, layer), g in d.groupby(["sae", "task", "layer"]):
        cb = g[g.condition == "clean_B"].drop_duplicates("pair_id").set_index("pair_id").D
        r = dict(sae=sae, task=task, layer=layer, n=len(cb))
        for p, (ft, tt) in PS.items():
            ef, et = eff(g, ft, cb.index, cb.values), eff(g, tt, cb.index, cb.values)
            if ef is not None and et is not None: r[f"cap{p}"] = np.nanmean(ef) / np.nanmean(et)
        rows.append(r)
    return pd.DataFrame(rows)

def bs(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]; i = rng.integers(0, len(v), (4000, len(v))); return v.mean(), np.percentile(v[i].mean(1), [2.5, 97.5])

for exp in ("P86", "P87"):
    C = cells(load(exp))
    if C.empty or "cap200" not in C:
        print(f"\n== {exp}: no cell has data (all skipped for memory)"); pd.DataFrame().to_csv(f"{OUT}/{exp}_cells.csv"); continue
    C["rise"] = C.cap200 - C.cap25; C.to_csv(f"{OUT}/{exp}_cells.csv", index=False)
    print(f"\n== {exp}: {len(C)} cells with data; tasks {sorted(C.task.unique())}")
    print(C.groupby(["layer", "sae"])[["cap25", "cap100", "cap200", "rise"]].mean().round(3).to_string())
    for c in ("cap25", "cap100", "cap200", "rise"):
        m, ci = bs(C[c]); print(f"  {c}: {m:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
try:
    C = pd.read_csv(f"{OUT}/P87_cells.csv")
except Exception:
    print("\nno replicate comparison possible"); sys.exit(0)
if "sae" not in C:
    print("\nno replicate comparison possible (P87: every cell skipped)"); sys.exit(0)
C["seed"] = np.where(C.sae.str.contains("seed1"), "s1", "s0"); C["base"] = C.sae.str.replace("_seed1", "", regex=False)
P = C.pivot_table(index=["task", "layer"], columns="seed", values=["cap25", "cap100", "cap200"]); 
print("\n== replicate (seed1 - seed0), per task-layer")
for c in ("cap25", "cap100", "cap200"):
    d = (P[(c, "s1")] - P[(c, "s0")]).dropna(); m, ci = bs(d); print(f"  {c}: mean diff {m:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]  mean|diff| {d.abs().mean():.3f}  n={len(d)}")
