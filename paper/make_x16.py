#!/usr/bin/env python
"""Appendix tables and figure for the natural-language tasks and the TopK training seeds, from results_all/cells.csv (scripts/collect_results.py)."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = Path(__file__).resolve().parent
C = pd.read_csv(H.parent / "results_all/cells.csv"); C = C[(C.role == "canonical") & (C.family == "das8v2_kl")]
PS = (25, 50, 100, 200)
N = C[C.exp.isin(["P82", "P83"])].copy(); N["model"] = np.where(N.exp == "P82", "Gemma 2", "Gemma 3")
TN = {"country_capital": "country--capital", "number_agreement": "number agreement"}
AN = {"none": "dictionary alone", "lin": "input ridge", "isot": "matched skip"}
rows = []
for (m, t, a), g in N.groupby(["model", "task", "addon"]):
    rows.append((m, t, a, g.share_U.mean(), *[g[f"cap_{p}"].mean() for p in PS], g.rise2.mean(), int((g.rise2 > 0).sum()), len(g)))
rows.sort(key=lambda r: (r[0], r[1], list(AN).index(r[2])))
body = "\n".join(f"{m} & {TN[t]} & {AN[a]} & {s:.2f} & " + " & ".join(f"{v:.2f}" for v in c) + f" & ${r:+.2f}$ & {k}/{n}\\\\" for m, t, a, s, *c, r, k, n in rows)
(H / "tables/tab_natural.tex").write_text(r"""\begin{table}[htbp]\centering\small
\caption{Natural-language tasks: capture by step size, means over four layers. Share: part of the unpatched effect carried by $U$. Last column: layers with a positive rise.}\label{tab:natural}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llllccccrc}\toprule
Model & Task & Readout & Share & $p{=}\tfrac14$ & $\tfrac12$ & $1$ & $2$ & Rise & Layers\\\midrule
""" + body + "\n\\bottomrule\\end{tabular}\\end{table}\n")
S = C[(C.exp == "P84") & (C.addon == "none")].copy()
S["kind"] = np.where(S.dictionary.str.contains("topkscr"), "scratch", "suite"); S["k"] = S.dictionary.str.extract(r"(?:_k|_l0)0?(\d+)")[0].astype(int)
S["seed"] = S.dictionary.str.extract(r"_s(\d)_")[0].fillna("--")
M = S.groupby(["k", "kind", "seed"])[[f"cap_{p}" for p in PS] + ["rise2"]].mean().reset_index()
body = "\n".join(f"{r.k} & {'public suite' if r.kind == 'suite' else 'ours, seed ' + r.seed} & " + " & ".join(f"{getattr(r, f'cap_{p}'):.3f}" for p in PS) + f" & ${r.rise2:+.3f}$\\\\" for r in M.itertuples())
(H / "tables/tab_seeds.tex").write_text(r"""\begin{table}[htbp]\centering\small
\caption{Training seeds: TopK dictionaries trained from scratch (0.74M tokens, 15 epochs) next to the public suite's TopK, Gemma~2 layer~12, mean over three tasks.}\label{tab:seeds}
\begin{tabular}{llccccr}\toprule
$k$ & Dictionary & $p{=}\tfrac14$ & $\tfrac12$ & $1$ & $2$ & Rise\\\midrule
""" + body + "\n\\bottomrule\\end{tabular}\\end{table}\n")
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(6.0, 2.1), sharey=True)
x = np.arange(4); xl = ["1/4", "1/2", "1", "2"]
for a, t, title in zip(ax[:2], TN, ("(a) country-capital", "(b) number agreement")):
    for m, col in (("Gemma 2", "#0072B2"), ("Gemma 3", "#D55E00")):
        for ad, ls in (("none", "-"), ("lin", "--")):
            g = N[(N.model == m) & (N.task == t) & (N.addon == ad)]
            a.plot(x, [g[f"cap_{p}"].mean() for p in PS], ls, color=col, marker="o", ms=2.5, lw=1.2, label=f"{m}, {'alone' if ad == 'none' else 'input ridge'}")
    a.set_title(title, fontsize=7)
for (k, kind, seed), g in S.groupby(["k", "kind", "seed"]):
    ax[2].plot(x, [g[f"cap_{p}"].mean() for p in PS], "-" if kind == "suite" else ":", color="#5C6670" if k == 40 else "#009E73", lw=1.3 if kind == "suite" else 1.0,
               label=(f"k={k} " + ("suite" if kind == "suite" else "ours (3 seeds)")) if seed in ("--", "0") else None)
ax[2].set_title("(c) TopK seeds", fontsize=7)
for a in ax:
    a.axhline(1, color="#1F2937", lw=0.6, ls="--"); a.set_xticks(x); a.set_xticklabels(xl); a.set_xlabel("step size p")
ax[0].set_ylabel("capture"); ax[0].set_ylim(0.2, 1.65)
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=5.5, ncol=4, loc="upper left", bbox_to_anchor=(0.06, 1.0)); ax[2].legend(frameon=False, fontsize=5.5, loc="upper left")
fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.9)); fig.savefig(H / "figs/fig_natural_seeds.pdf")
