#!/usr/bin/env python
"""Appendix figure: trained steering vector (P88/P89). Ratio of the routed to the direct logit effect by task, for the dictionary alone and the two label-free readouts, at two doses; data analysis/batch10/x15/steer_opt_cells.csv."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
R = Path(__file__).resolve().parent.parent; O = Path(__file__).resolve().parent / "figs"
T = pd.read_csv(R / "analysis/batch10/x15/steer_opt_cells.csv"); T = T[T["var"] == "trained"]
COL = {"none": "#5C6670", "lin": "#D55E00", "isot": "#0072B2"}; LAB = {"none": "dictionary alone", "lin": "input ridge", "isot": "matched scalar skip"}
tasks = [("ioi_control", "IOI"), ("add_chain", "running sum"), ("entity_track", "object tracking"), ("people_cities", "people-cities")]
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(6.0, 2.2), sharey=True)
for a, c in zip(ax, (1, 2)):
    x = np.arange(len(tasks)); w = 0.26
    for k, ad in enumerate(("none", "lin", "isot")):
        v = [T[(T.task == t) & (T.c == c) & (T["add"] == ad)].eff_feat.sum() / T[(T.task == t) & (T.c == c) & (T["add"] == ad)].eff_true.sum() for t, _ in tasks]
        a.bar(x + (k - 1) * w, v, w, color=COL[ad], label=LAB[ad])
    a.axhline(1, color="#1F2937", lw=0.7, ls="--"); a.set_xticks(x); a.set_xticklabels([n for _, n in tasks], rotation=20, ha="right", fontsize=6.5)
    te = [T[(T.task == t) & (T.c == c) & (T["add"] == "none")].eff_true.mean() for t, _ in tasks]
    a.set_title(f"dose $c={c}$", fontsize=7)
ax[0].set_ylabel("routed / direct effect"); ax[0].set_ylim(0, 1.32); ax[0].legend(frameon=False, fontsize=6, loc="upper center", ncol=3, bbox_to_anchor=(1.0, 1.0))
fig.tight_layout(pad=0.4); fig.savefig(O / "fig_steer_trained.pdf")
print("ok")
