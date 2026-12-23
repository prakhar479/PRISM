#!/usr/bin/env python
"""Headline numbers of the paper against results_all/cells.csv. usage: python analysis/meta/paper_check.py  -> results_all/paper_check.csv"""
import pandas as pd
C = pd.read_csv("results_all/cells.csv"); C = C[(C.role == "canonical") & (C.family == "das8v2_kl")]
A = C[C.addon == "none"]; g3, g2 = A[A.exp == "P66"], A[A.exp == "P67"]; S = A[A.exp == "P70"].groupby("dictionary")[["cap_25", "cap_100", "cap_200", "rise2"]].mean()
L = C[C.exp.isin(["P74", "P75"]) & (C.addon == "lin")]
rows = []
def add(where, what, paper, got, tol=0.006): rows.append(dict(where=where, quantity=what, paper=paper, collected=round(float(got), 3), match=abs(float(got) - paper) <= tol))
for p, v3, v2 in ((25, .53, .63), (100, .63, .80), (200, .86, .90)):
    add("sec:step", f"Gemma 3 sweep capture p={p/100:g}", v3, g3[f"cap_{p}"].mean()); add("sec:step", f"Gemma 2 sweep capture p={p/100:g}", v2, g2[f"cap_{p}"].mean())
add("sec:step", "Gemma 3 rise", .33, g3.rise2.mean()); add("sec:step", "Gemma 2 rise", .27, g2.rise2.mean())
add("sec:step", "Gemma 3 L22 rise", .05, g3[g3.layer == 22].rise2.mean()); add("sec:step", "Gemma 2 L24 rise", .02, g2[g2.layer == 24].rise2.mean())
for p, v3, v2 in ((100, .51, .65), (200, 1.02, 1.03)):
    for n, g, v in (("Gemma 3", g3, v3), ("Gemma 2", g2, v2)):
        add("sec:step", f"{n} flip capture p={p/100:g} (mean of per-setting ratios)", v, (g[f"flip_feat_{p}"] / g[f"flip_true_{p}"].clip(lower=1e-9)).mean(), .006)
for what, v, got in (("quarter-step min", .26, S.cap_25.min()), ("quarter-step max", .58, S.cap_25.max()), ("double-step min", .92, S.cap_200.min()), ("double-step max", .98, S.cap_200.max()),
                     ("rise min", .40, S.rise2.min()), ("rise max", .66, S.rise2.max()), ("natural-step max (bound 'below 0.81')", .80, S.cap_100.max())):
    add("sec:arch", "suite " + what, v, got)
add("fig calibration", "input ridge, lowest mean over p", .94, min(L[f"cap_{p}"].mean() for p in (25, 50, 100, 200))); add("fig calibration", "input ridge, highest mean over p", 1.03, max(L[f"cap_{p}"].mean() for p in (25, 50, 100, 200)))
K = pd.read_csv("analysis/batch10/x17/skip_cells.csv")
add("app:more", "skip minus fine-tune, quarter step, min", .13, K.skip_minus_klft_25.min()); add("app:more", "skip minus fine-tune, quarter step, max", .19, K.skip_minus_klft_25.max())
add("app:more", "rise, skip (mean of 6)", .21, K.rise_skipft.mean()); add("app:more", "rise, fine-tune (mean of 6)", .34, K.rise_klft.mean())
T = pd.DataFrame(rows); T.to_csv("results_all/paper_check.csv", index=False)
print(T.to_string(index=False)); print(f"{T.match.sum()}/{len(T)} match")
