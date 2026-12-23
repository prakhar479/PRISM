#!/usr/bin/env python
"""Cross-experiment analyses on results_all/cells.csv (scripts/collect_results.py): rerun noise from duplicate runs, and how general the step-size effect is
across every titrated cell. POST HOC and pooled over dependent cells: descriptive only. usage: python analysis/meta/meta.py > analysis/meta/readings.txt"""
import numpy as np, pandas as pd
pd.set_option("display.width", 200)
C = pd.read_csv("results_all/cells.csv"); I = pd.read_csv("results_all/runs.csv")
C = C[C.family == "das8v2_kl"]
K = ["exp", "task", "layer", "dictionary", "addon"]
# ---- rerun noise: replicate run vs canonical run of the same experiment and cell (same config; DAS refit, other node / commit)
m = C[C.role == "replicate"].merge(C[C.role == "canonical"], on=K, suffixes=("_r", "_c"))
print(f"== RERUN NOISE: {len(m)} cell pairs from {m.exp.nunique()} experiments ({', '.join(sorted(m.exp.unique()))})")
for c in ("cap_25", "cap_50", "cap_100", "cap_200", "rise2"):
    d = (m[c + "_r"] - m[c + "_c"]).abs().dropna()
    if len(d): print(f"{c:8s} n={len(d):4d} median |diff| {d.median():.4f}  90th {d.quantile(.9):.4f}  max {d.max():.3f}")
# ---- generality: every canonical titrated cell with the plain dictionary; one row per (task, layer, dictionary), newest experiment wins
A = C[(C.role == "canonical") & (C.addon == "none")].dropna(subset=["rise2"]).drop_duplicates(["task", "layer", "dictionary"], keep="last").copy()
A["model"] = np.where(A.dictionary.str.contains("gs2_4b"), "gemma3-4b", np.where(A.dictionary.str.contains("gs2"), "gemma3-1b", "gemma2-2b"))
print(f"\n== GENERALITY: {len(A)} distinct (task, layer, dictionary) cells, {A.dictionary.nunique()} dictionaries")
T = A.groupby("task").agg(cells=("rise2", "size"), share_U=("share_U", "mean"), cap_25=("cap_25", "mean"), cap_100=("cap_100", "mean"), cap_200=("cap_200", "mean"), rise2=("rise2", "mean"))
T["frac_rise_pos"] = A.groupby("task").rise2.apply(lambda x: (x > 0).mean()); T["frac_cap100_below1"] = A.groupby("task").cap_100.apply(lambda x: (x < 1).mean())
print(T.round(3).to_string())
for name, g in [("all", A), ("four original tasks", A[A.task.isin(["add_chain", "entity_track", "ioi_control", "people_cities"])])]:
    print(f"{name}: rise2 > 0 in {(g.rise2 > 0).mean():.3f} of {len(g)}; cap_100 < 1 in {(g.cap_100 < 1).mean():.3f}; cap_25 < 1 in {(g.cap_25 < 1).mean():.3f}")
print(A.groupby("model").agg(cells=("rise2", "size"), frac_rise_pos=("rise2", lambda x: (x > 0).mean()), rise2=("rise2", "median")).round(3).to_string())
# ---- do the from-scratch TopK dictionaries (P84) fall on the suite's capture-vs-fidelity line?
import glob
F = pd.read_csv("analysis/batch8/x12/arch_fidelity.csv"); F = F[F.addon.isna()].drop_duplicates("dict")
M = pd.read_csv("analysis/batch8/x12/arch_summary.csv").merge(F[["dict", "fvu", "ce_delta"]], left_on="sae", right_on="dict"); M = M[M.arch != "standard"]
G = pd.concat([pd.read_csv(f) for f in glob.glob("results_all/raw/PF/*/fidelity.csv")]); G = G[G["dict"].str.contains("topk")].drop_duplicates("dict").set_index("dict")
cap = C[(C.exp == "P84") & (C.role == "canonical") & (C.addon == "none")].groupby("dictionary").cap_100.mean()
for x in ("fvu", "ce_delta"):
    s, i = np.polyfit(M[x], M.cap100, 1); res = M.cap100 - (s * M[x] + i)
    print(f"\n== capture(1) = {i:.3f} {s:+.3f} * {x}: {len(M)} suite dictionaries, residual sd {res.std():.3f}, max {res.abs().max():.3f}; suite {x} range {M[x].min():.3f}-{M[x].max():.3f}")
    for n, v in cap.items():
        if n in G.index: print(f"   {n:36s} {x} {G[x][n]:.3f}  capture {v:.3f}  residual {v - (s * G[x][n] + i):+.3f}")
