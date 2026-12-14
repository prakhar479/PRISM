#!/usr/bin/env python
"""Figure and table of the ground-truth toy (analysis/toy/local_grid2): capture against step size for sparse architectures vs PCA / dense bottleneck AE."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "analysis" / "toy" / "local_grid2"
d = pd.read_csv(R / "toy_all.csv")
K = [0.0625, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
cols = [f"cap_{k}" for k in K]
sel = d[(d.regime != "atom") & (((d.family == "sae") & (d.l0 <= 40)) | (d.family != "sae"))]
g = sel.groupby("arch")[cols].mean()
names = {"standard": "ReLU+L1", "topk": "TopK", "batchtopk": "BatchTopK", "jumprelu": "JumpReLU", "gated": "Gated", "matryoshka": "Matryoshka", "pca": "PCA (linear)", "dense_ae": "dense bottleneck AE"}
fig, ax = plt.subplots(figsize=(3.2, 2.5))
for a in ["jumprelu", "topk", "batchtopk", "gated", "matryoshka", "standard"]:
    ax.plot(K, g.loc[a], "-o", ms=2.5, lw=1.1, label=names[a])
ax.plot(K, g.loc["pca"], "k--", lw=1.4, label=names["pca"]); ax.plot(K, g.loc["dense_ae"], "k:", lw=1.6, label=names["dense_ae"])
ax.set_xscale("log", base=2); ax.set_xlabel("step size (std of the variable)"); ax.set_ylabel("capture"); ax.axvline(1, color="grey", lw=0.5)
ax.legend(fontsize=5.5, frameon=False, ncol=2); ax.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(Path(__file__).resolve().parent / "figs" / "fig_toy_gt.pdf")
rows = [f"{names[a]} & " + " & ".join(f"{g.loc[a, c]:.2f}" for c in (cols[0], cols[2], cols[3], cols[4], cols[5], cols[7])) + " \\\\" for a in ["jumprelu", "topk", "batchtopk", "gated", "matryoshka", "standard", "pca", "dense_ae"]]
(Path(__file__).resolve().parent / "tables" / "tab_toy_gt.tex").write_text("\\begin{table}[h]\\centering\\small\\setlength{\\tabcolsep}{4pt}\n\\caption{Ground-truth toy: mean capture by step size (in standard deviations of the variable; 1 = natural), dense-variable worlds (rank 1 and rank 8; $d=64$, 128 or 256 features, two variable scales), sparse models with realised $L_0\\le40$ (\\emph{all} models of $L_0\\le40$ are averaged, including the poorly fitting ones), 12 worlds $\\times$ 2 seeds.}\\label{tab:toygt}\n\\begin{tabular}{lcccccc}\\toprule\n & 1/16 & 1/2 & 1 & 2 & 4 & 16 \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
print(g.round(3).to_string())
