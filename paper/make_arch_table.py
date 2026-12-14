#!/usr/bin/env python
"""Architecture table (main text) and per-task table (appendix) from analysis/batch8/x12/*.csv -> paper/tables/tab_arch.tex, tab_arch_tasks.tex."""
import pandas as pd
from pathlib import Path
B = Path(__file__).resolve().parent.parent / "analysis" / "batch8" / "x12"; T = Path(__file__).resolve().parent / "tables"
M = pd.read_csv(B / "arch_dose.csv"); L = pd.read_csv(B / "arch_ladder.csv"); C = pd.read_csv(B / "arch_cells.csv")
names = {"standard": "ReLU + L1", "topk": "TopK", "batchtopk": "BatchTopK", "jumprelu": "JumpReLU", "gated": "Gated", "matryoshka": "Matryoshka", "p_anneal": "P-anneal", "gemmascope_jumprelu": "JumpReLU (Gemma Scope)"}
order = ["standard", "topk", "batchtopk", "jumprelu", "gemmascope_jumprelu", "gated", "matryoshka", "p_anneal"]
M = M.merge(L[["arch", "l0_nom", "gain_lin", "gain_isot"]], on=["arch", "l0_nom"])
M["o"] = M.arch.map({a: i for i, a in enumerate(order)}); M = M.sort_values(["o", "l0_nom"])
rows = [f"{names[r.arch]} & {r.l0_real:.0f} & {r.fvu:.2f} & {r.cap25:.2f} & {r.cap100:.2f} & {r.cap200:.2f} & {r.gain_lin:+.2f} & {r.gain_isot:+.2f} \\\\" for r in M.itertuples()]
open(T / "tab_arch.tex", "w").write("\\begin{table}[t]\\caption{Gemma~2~2B layer~12, 16k dictionaries from one training suite (plus the Gemma Scope JumpReLU): realised $L_0$ and FVU on generic text; task-mean capture for a quarter, the natural and a double step; change in capture from the input ridge and from the scalar skip. Three tasks, rank-8 DAS subspaces shared by all dictionaries; one dictionary per cell.}\\label{tab:arch}\n\\centering\\small\\setlength{\\tabcolsep}{4pt}\n\\resizebox{\\columnwidth}{!}{\\begin{tabular}{lrrcccrr}\\toprule\n& $L_0$ & FVU & \\multicolumn{3}{c}{capture at step} & \\multicolumn{2}{c}{$\\Delta$ capture} \\\\\n\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}\nDictionary & & & $\\tfrac14$ & 1 & 2 & input ridge & scalar skip \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}}\\end{table}\n")
P = C.pivot_table(index=["arch", "l0_nom"], columns="task", values="cap100").reset_index()
P["o"] = P.arch.map({a: i for i, a in enumerate(order)}); P = P.sort_values(["o", "l0_nom"])
rows = [f"{names[r.arch]} & {r.l0_nom} & {r.add_chain:.2f} & {r.people_cities:.2f} & {r.entity_track:.2f} \\\\" for r in P.itertuples()]
open(T / "tab_arch_tasks.tex", "w").write("\\begin{table}[h]\\caption{Capture at the natural step per task, Gemma~2~2B layer~12 16k dictionaries (nominal $L_0$ in the second column).}\\label{tab:arch-tasks}\n\\centering\\small\n\\begin{tabular}{lrccc}\\toprule\nDictionary & $L_0$ & running sum & people--cities & object tracking \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
print("ok")
