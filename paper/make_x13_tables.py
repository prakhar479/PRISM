#!/usr/bin/env python
"""Tables of the generality and calibration runs (analysis/batch9/x13/*.csv) -> paper/tables/tab_l0depth.tex, tab_widths.tex, tab_calibration.tex, tab_gainmatch.tex."""
import numpy as np, pandas as pd
from pathlib import Path
A = Path(__file__).resolve().parent.parent / "analysis" / "batch9" / "x13"; T = Path(__file__).resolve().parent / "tables"
names = {"standard": "ReLU + L1", "topk": "TopK", "batchtopk": "BatchTopK", "jumprelu": "JumpReLU", "gated": "Gated", "matryoshka": "Matryoshka", "p_anneal": "P-anneal"}


def wr(name, cap, lab, body, cols):
    (T / name).write_text("\\begin{table}[t]\\caption{" + cap + "}\\label{" + lab + "}\\centering\\small\\begin{tabular}{" + cols + "}\\toprule\n" + body + "\\bottomrule\\end{tabular}\\end{table}\n")


# L0 x depth (Gemma 2, Gemma Scope 16k JumpReLU)
S = pd.read_csv(A / "p73_summary.csv")
rows = []
for L, g in S.groupby("layer"):
    g = g.sort_values("l0")
    rows.append(f"{L} & " + " & ".join(f"{int(r.l0)}: {r.cap100:.2f}" for r in g.itertuples()) + f" & {g.iloc[len(g) // 2].rise:+.2f} \\\\")
wr("tab_l0depth.tex", "Capture at the natural step (task mean) for the five released sparsities of the Gemma Scope 16k JumpReLU dictionary at four depths of Gemma~2~2B, written as ``$L_0$: capture''; last column: capture at the double step minus at a quarter step, at the median sparsity.",
   "tab:l0depth", "Layer & \\multicolumn{5}{c}{sparsity ($L_0$): capture} & Step-size rise \\\\\n\\midrule\n" + "\n".join(rows) + "\n", "rlllllr")

# widths
C = pd.read_csv(A / "p72_cells.csv")
M = C.groupby(["width", "arch", "sae"], as_index=False, dropna=False)[["cap25", "cap100", "cap200"]].mean()
M["l0"] = M.sae.str.extract(r"_l0(\d+)")[0].astype(float)
rows = []
for arch in names:
    for w in ("4k", "65k"):
        for r in M[(M.arch == arch) & (M.width == w)].sort_values("l0").itertuples():
            rows.append(f"{names[arch]} & {w} & {'' if np.isnan(r.l0) else int(r.l0)} & {r.cap25:.2f} & {r.cap100:.2f} & {r.cap200:.2f} & {r.cap200 - r.cap25:+.2f} \\\\")
wr("tab_widths.tex", "Architectures of one training suite at widths 4k and 65k (Gemma~2~2B layer~12, task mean): capture at a quarter, the natural and a double step, and the rise. Sparsity is the nominal $L_0$ (blank: set by a penalty without a recorded $L_0$).",
   "tab:widths", "Architecture & Width & $L_0$ & $p{=}\\tfrac14$ & $p{=}1$ & $p{=}2$ & Rise \\\\\n\\midrule\n" + "\n".join(rows) + "\n", "llrrrrr")

# calibration
R = pd.read_csv(A / "calibration_cells.csv"); caps = ["cap25", "cap50", "cap100", "cap200"]
rng = np.random.default_rng(0)
def bs(v, f=np.mean):
    v = np.asarray(v, float); i = rng.integers(0, len(v), (3000, len(v))); x = [f(r) for r in v[i]]; return f(v), np.percentile(x, [2.5, 97.5])
lab = {"none": "Dictionary alone", "lin": "Input ridge", "isot": "Scalar skip"}
rows = []
for ad in ("none", "lin", "isot"):
    g = R[R["add"] == ad]
    cells = []
    for c in caps:
        m, ci = bs(g[c]); cells.append(f"{m:.2f}")
    gg = g[g.tt100 >= 0.10]; ag = (gg.ft100 / gg.tt100).values
    m, ci = bs(ag, np.median)
    dev, dci = bs((g[caps] - 1).abs().mean(1))
    rows.append(f"{lab[ad]} & " + " & ".join(cells) + f" & {dev:.2f} & {m:.2f} \\\\")
wr("tab_calibration.tex", "Calibrated patching: capture of the features-only write-back at a quarter, half, the natural and a double step (mean over 30 cells; intervals in the text), mean $|\\text{capture}-1|$ over the four sizes, and the median ratio of answers flipped by the features-only write-back to those flipped by the true one at the natural step (cells where the true write-back flips at least 10\\%).",
   "tab:calib", "Readout & $p{=}\\tfrac14$ & $p{=}\\tfrac12$ & $p{=}1$ & $p{=}2$ & $\\overline{|\\text{cap}-1|}$ & Flip ratio \\\\\n\\midrule\n" + "\n".join(rows) + "\n", "lllllcc")

# gain matching (deduplicated cells)
G = pd.read_csv(A / "gain_matched_cells.csv")
rows = []
for ex, nm in (("P76", "Gemma 3 (18 cells)"), ("P77", "Gemma 2 (12 cells)"), ("all", "Pooled (30 cells)")):
    g = G if ex == "all" else G[G.exp == ex]
    base = (g.cap_s100 - 1).abs().mean()
    out = [f"{nm} & {base:.2f}"]
    for c in ("generic", "pairs"):
        d = (g[f"cap_gm_gamma_{c}"] - 1).abs()
        out += [f"{d.mean():.2f}", f"{(d <= 0.15).mean():.2f}"]
    rows.append(" & ".join(out) + " \\\\")
wr("tab_gainmatch.tex", "Held-out gain matching: the features-only write-back scaled by $1/\\gamma$ with $\\gamma$ measured without labels on generic text (step 10\\% of the residual norm) or on the real pair differences. Mean $|\\text{capture}-1|$ before and after, and the share of cells within 0.15 of 1.",
   "tab:gainmatch", "Cells & Unscaled & \\multicolumn{2}{c}{generic-text gain} & \\multicolumn{2}{c}{pair-difference gain} \\\\\n & $\\overline{|\\text{cap}-1|}$ & $\\overline{|\\text{cap}-1|}$ & within 0.15 & $\\overline{|\\text{cap}-1|}$ & within 0.15 \\\\\n\\midrule\n" + "\n".join(rows) + "\n", "lccccc")
print("ok")
