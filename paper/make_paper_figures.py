#!/usr/bin/env python
"""Figures new to the paper (batch 7). Reads analysis/batch7/*.csv; writes paper/figs/*.pdf.  python paper/make_paper_figures.py"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figs"
A = ROOT / "analysis" / "batch7"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "pdf.fonttype": 42})
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#7f7f7f"

# ---- Fig: capture vs step size (p <= 2)
t = pd.read_csv(A / "titration_le2_cells.csv")
ps = [0.25, 0.5, 1, 2]
cols = ["cap_25", "cap_50", "cap_100", "cap_200"]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
for ax, (m, name) in zip(axs, (("g3", "Gemma 3 1B (small L0)"), ("g2", "Gemma 2 2B (16k)"))):
    s = t[t.model == m]
    for (task, layer), g in s.groupby(["task", "layer"]):
        ax.plot(ps, g[cols].values[0], color=GREY, alpha=0.35, lw=0.7)
    dip = s[s.layer.isin([13, 15, 17])] if m == "g3" else s[s.layer.isin([12, 18])]
    oth = s.drop(dip.index)
    ax.plot(ps, oth[cols].mean().values, color=BLUE, lw=2, marker="o", ms=3.5, label="other layers (mean)")
    ax.plot(ps, dip[cols].mean().values, color=ORANGE, lw=2, marker="o", ms=3.5, label="dip / mid layers (mean)")
    ax.axhline(1, color="k", lw=0.5, ls=":")
    ax.set_xscale("log", base=2); ax.set_xticks(ps); ax.set_xticklabels(["1/4", "1/2", "1", "2"])
    ax.set_xlabel("step size $p$ (multiples of the natural difference)"); ax.set_title(name, fontsize=8)
axs[0].set_ylabel("capture"); axs[0].legend(frameon=False, fontsize=7, loc="lower right"); axs[0].set_ylim(0, 1.15)
fig.tight_layout(); fig.savefig(OUT / "fig_stepsize.pdf"); plt.close(fig)

# ---- Fig: repair arms
c = pd.read_csv(A / "arms_cells.csv")
arms = [("base", "dict.\nalone"), ("lin", "input\nridge"), ("isot", "scalar\nskip"), ("iso", "scalar\nridge"), ("slin", "sub-thr.\nridge"),
        ("mslin", "mirror\nridge"), ("nrslin", "near\nhalf"), ("fslin", "far\nhalf"), ("hslin", "random\nhalf")]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
for ax, (m, name) in zip(axs, (("g3", "Gemma 3 (9 cells)"), ("g2", "Gemma 2 (6 cells)"))):
    s = c[c.model == m]
    x = np.arange(len(arms))
    ax.bar(x, [s[a].mean() for a, _ in arms], color=[GREY if a == "base" else (BLUE if a in ("lin", "isot", "iso") else ORANGE) for a, _ in arms], alpha=0.85, width=0.7)
    for i, (a, _) in enumerate(arms):
        ax.plot(np.full(len(s), i) + np.linspace(-0.2, 0.2, len(s)), s[a].values, ".", color="k", ms=2.5, alpha=0.6)
    ax.axhline(1, color="k", lw=0.5, ls=":")
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in arms], fontsize=6)
    ax.set_title(name, fontsize=8)
axs[0].set_ylabel("capture"); axs[0].set_ylim(0, 1.3)
fig.tight_layout(); fig.savefig(OUT / "fig_arms.pdf"); plt.close(fig)
# ---- Fig: atlas (capture by depth), regenerated from paper_artifacts/tables/T01_atlas.csv
T = pd.read_csv(ROOT / "paper_artifacts" / "tables" / "T01_atlas.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
tcol = {"people_cities": "#0072B2", "entity_track": "#D55E00", "ioi_control": "#009E73", "add_chain": "#CC79A7"}
tname = {"people_cities": "people-cities", "entity_track": "object tracking", "ioi_control": "IOI", "add_chain": "add-chain"}
for ax, (m, dsel, title) in zip(axs, (("gemma3-1b", ["small L0", "big L0"], "Gemma 3 1B (Gemma Scope 2)"), ("gemma2-2b", ["16k"], "Gemma 2 2B (Gemma Scope, 16k)"))):
    for task, col in tcol.items():
        for k, d in enumerate(dsel):
            g = T[(T.model == m) & (T.task == task) & (T.dictionary == d)].groupby("layer").capture.mean()
            if len(g):
                ax.plot(g.index, g.values, color=col, lw=1.6 if k == 0 else 1.0, ls="-" if k == 0 else "--", alpha=1 if k == 0 else 0.6,
                        label=(tname[task] if k == 0 else None))
    ax.axhline(1, color="k", lw=0.5, ls=":"); ax.set_xlabel("layer"); ax.set_title(title, fontsize=9)
axs[0].set_ylabel("capture"); axs[0].legend(frameon=False, fontsize=7, loc="lower left"); axs[1].legend(frameon=False, fontsize=7, loc="lower left"); axs[0].set_ylim(0, 1.3)
axs[0].text(0.98, 0.04, "solid: small $L_0$; dashed: big $L_0$", transform=axs[0].transAxes, ha="right", fontsize=6.5)
fig.tight_layout(); fig.savefig(OUT / "fig_atlas.pdf"); plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
