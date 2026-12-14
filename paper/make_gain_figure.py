#!/usr/bin/env python
"""Teaser figure: the reconstruction channel's gain (capture) against step size. (a) two models at their mid-depth layers, (b) fifteen dictionaries of seven architectures at one site."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
R = Path(__file__).resolve().parent.parent
P = [0.25, 0.5, 1, 2]
t = pd.read_csv(R / "analysis/batch7/titration_le2_cells.csv")
a = pd.read_csv(R / "analysis/batch8/x12/arch_summary.csv")
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.25), sharey=True)
c = ["cap_25", "cap_50", "cap_100", "cap_200"]
for model, layers, col, lab in (("g3", [13, 15, 17], "#c2410c", "Gemma 3 1B, layers 13/15/17"), ("g2", [12, 18], "#1d4ed8", "Gemma 2 2B, layers 12/18")):
    d = t[(t.model == model) & t.layer.isin(layers)]
    m = d[c].mean().values
    ax[0].plot(P, m, "-o", color=col, lw=1.6, ms=3.5, label=lab)
    ax[0].fill_between(P, d[c].min().values, d[c].max().values, color=col, alpha=0.12, lw=0)
ax[0].set_title("(a) language models, mid-depth", fontsize=7.5)
names = {"standard": "ReLU+L1", "topk": "TopK", "batchtopk": "BatchTopK", "jumprelu": "JumpReLU", "gated": "Gated", "matryoshka": "Matryoshka", "p_anneal": "P-anneal", "gemmascope_jumprelu": "Gemma Scope"}
cols = {"standard": "#6b7280", "topk": "#0f766e", "batchtopk": "#0891b2", "jumprelu": "#c2410c", "gated": "#7c3aed", "matryoshka": "#be185d", "p_anneal": "#a16207", "gemmascope_jumprelu": "#111827"}
seen = set()
for r in a.itertuples():
    y = [r.cap25, r.cap50, r.cap100, r.cap200]
    ax[1].plot(P, y, "-", color=cols[r.arch], lw=1.1, alpha=0.9, label=names[r.arch] if r.arch not in seen else None); seen.add(r.arch)
ax[1].set_title("(b) fifteen dictionaries, one site (Gemma 2 layer 12)", fontsize=7.5)
for x in ax:
    x.axhline(1, color="k", lw=0.7, ls="--"); x.set_xscale("log", base=2); x.set_xticks(P); x.set_xticklabels(["1/4", "1/2", "1", "2"])
    x.set_xlabel("step size $p$ (1 = natural difference)", fontsize=7.5); x.tick_params(labelsize=7); x.set_ylim(0.2, 1.08)
ax[0].set_ylabel("capture (gain along $U$)", fontsize=7.5)
ax[0].text(0.27, 1.02, "no attenuation", fontsize=6.5, va="bottom")
ax[0].legend(fontsize=6.3, frameon=False, loc="lower right"); ax[1].legend(fontsize=5.8, frameon=False, ncol=2, loc="lower right")
fig.tight_layout(pad=0.4); fig.savefig(Path(__file__).resolve().parent / "figs" / "fig_gain.pdf")
print("ok")
