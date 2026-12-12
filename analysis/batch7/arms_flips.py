"""Flip capture of every ladder arm at the natural step (feat_A_along_U): share of pairs whose top-1 becomes the A answer, relative to the true write-back (full_along_U). python arms_flips.py <runs dir>"""
import sys, glob
import numpy as np, pandas as pd
R = sys.argv[1]
ARMS = ["base", "lin", "iso", "isot", "slin", "mslin", "nrslin", "fslin", "hslin", "h2slin"]
rows = []
for exp, m in (("P64", "g3"), ("P65", "g2")):
    d = pd.read_parquet(glob.glob(f"{R}/{exp}/*/per_pair.parquet")[0], columns=["pair_id", "task", "layer", "sae", "condition", "estimator", "top1_id", "ans_A_id", "f_pilot"])
    d = d[d.f_pilot.astype(bool) & d.estimator.str.startswith("das8")].copy()
    d["flip"] = (d.top1_id == d.ans_A_id).astype(float); d["addon"] = d.sae.str.split("__").str[1].fillna("base")
    for (task, layer), g in d.groupby(["task", "layer"]):
        t = g[(g.condition == "full_along_U") & (g.addon == "base")].flip.mean()
        r = dict(model=m, task=task, layer=int(layer), true_flip=t)
        for a in ARMS:
            r[a] = g[(g.condition == "feat_A_along_U") & (g.addon == a)].flip.mean() / t if t > 0.02 else np.nan
        rows.append(r)
t = pd.DataFrame(rows); t.to_csv("arms_flips.csv", index=False)
pd.set_option("display.width", 220); print(t.round(2).to_string(index=False)); print(t.groupby("model")[ARMS].mean().round(3))
