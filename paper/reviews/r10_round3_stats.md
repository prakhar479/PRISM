# r10 round-3 statistics and reproducibility audit

Re-derived from analysis/paper_extra/*.csv, T01_atlas.csv, T09_placebo_vs_real.csv. Raw P66/P67 per-pair parquet is not in the repo (only tests/_tiny_runs), so the A/B bootstraps were checked from the stored CSVs, not re-run.

## Status

| Item | Status |
|---|---|
| Denominator 8.98/3.38/5.39/2.35, feat 5.68/4.29, >=29/22 SE, CI width <=0.05 | OK (0.055 for g3 rounds to 0.05; say "at most 0.055") |
| Tertiles 0.603/0.622/0.635, 0.781/0.797/0.801; 6/18, 4/12 | OK (cells) |
| Tertile diffs +0.032, +0.020 and CIs | Reproducible from script; method problems (below) |
| Placebo mean -0.005, 8/13 within 0.07, 8/13 placebo larger, 11/2 verdicts | OK |
| "0.562 random vs 0.559 real; 0.550 and 0.554 placebo" | OK (0.5618/0.5594; 0.5500/0.5540). Column order in the sentence is confusing |
| Density +0.091 [0.066, 0.115]; per-task means; 13-17 and 0-7 values | OK numerically; scope/wording problems |
| Random-null ratios 0.008 (max 0.019) g3; 0.003 (max 0.009) g2 | OK |
| Random-null intervals "up to [-5.6, +10.9]" | WRONG. Stored range is [-12.8, +17.3] (g3 min lo -12.78; g2 hi 17.30) |
| Abstract claims (>=0.9 at layers 0-3; 0.37-0.39 at L15; 86-90%/53-63%; +0.29) | Supported (T01, tab:step, contrasts paragraph) |
| Every cited \cref/label | All resolve (checked labels in main, appendix, tables) |

## Problems

**1. Tertile analysis is not a clean test (selection bias in the same direction as the finding).** The clean effect is D(A)-D(B) and the write-back effects are measured as patched D minus D(B) (`sub(cb.D)`), so binning on the clean effect also bins on -D(B), a term shared by numerator and denominator. Adding a common shift c to both moves a ratio below 1 toward 1 if c>0 and away if c<0, which pushes the large tertile up and the small tertile down: the sign the paper reads as agreeing with the titration. Pairs with a large clean effect are also pairs with a large true write-back (the denominator), so the tertiles also differ in the response regime, not only in step size. The pair-level proxy is therefore confounded, and the ratio of bin means is a ratio of noisy quantities. Note it is also a weak test: the result is null. Replace the sentence in the appendix with:

> "Binning pairs by the clean effect $\Delta(A)-\Delta(B)$ is only a rough check: the binning variable shares the $\Delta(B)$ term with both the numerator and the denominator of capture, and large-clean-effect pairs are also those with a large true write-back, so a rise across tertiles can arise from selection alone. Capture is 0.603/0.622/0.635 ... [as before]. We do not treat this as evidence for or against step-size dependence; the titration is the test."

and in main.tex (caveats) replace "The natural variation in step size tells the same story only weakly: binning pairs by their clean effect, capture is ... higher in the top than in the bottom tertile (\cref{app:extra})." with:

> "A within-distribution check (capture by tertile of the clean effect) is confounded by selection on a term shared with the ratio and is uninformative: the top-minus-bottom difference is $+0.03$ [$-0.01$, $+0.08$] (Gemma~3) and $+0.02$ [$-0.01$, $+0.04$] (Gemma~2) (\cref{app:extra})."

**2. Layer-cluster bootstrap.** Implementation is correct (resample layers with replacement, mean of layer means, percentile CI, seed 0, 2000 draws), but Gemma 3 has 6 and Gemma 2 has 4 layers in these cells; with 4 clusters there are only 35 distinct resamples and percentile intervals undercover. Call them "layer-cluster percentile intervals (6 and 4 layers; descriptive)" in the appendix and in the tab:step caption ("95%" there should read "percentile bootstrap intervals over 6 / 4 layers, descriptive"). None of the app:extra intervals is Bonferroni-adjusted; the main text's "Bonferroni over four" applies only to the primary contrasts, so no relabelling is required, but add "unadjusted" after "(layer-cluster intervals)" in the app:extra step-size bullet.

**3. Placebo.** Mean difference is arithmetic cancellation of opposing signs: placebo minus real averages +0.046 at layers 3-16 (11 layers; 10 positive) and -0.122 at layers 17-22 (3 layers: -0.15, -0.14, -0.16), per-layer SD 0.092, so the interval for the mean (which treats layers as exchangeable) does not show equivalence. Five layers differ by more than 0.07. Replace main.tex sentence with:

> "Placebo pairs that differ in answer-irrelevant content have a whole-difference gain close to real pairs' on average (placebo minus real $-0.005$ [$-0.055$, $+0.041$] over 13 Gemma~3 layers), but the sign is layer-dependent (placebo higher by about $0.05$ at layers 3--16, lower by about $0.12$ at layers 17--22; within $0.07$ at 8 of 13 layers), so we claim only that the deficit is not specific to the answer variable, not that the two gains are equal."

Appendix: the sentence "so the attenuation is generic" is fine, but add "(placebo pairs are a different pair set; the 0.562/0.559 and 0.550/0.554 are gains of random-direction vs real/placebo differences, read as random then real)". Abstract "placebo pairs show a similar one" is acceptable.

**4. Density comparison.** (a) +0.091 averages all 26 Gemma 3 layers x 3 tasks, 8 of them shallow layers where capture is near 1 (ceiling, diff 0.006-0.04); on the dip layers 9-22 it is +0.137. The unweighted layer mean depends on layer sampling. (b) Gemma 2 dictionaries in T01 are 16k vs 65k (width), not L0, so "denser ... +0.03 on Gemma 2" is mislabelled; check against the Gemma Scope config and, if width, say so. (c) Non-independent of recipe. Replace main.tex clause with:

> "a denser dictionary raises capture on Gemma~3 ($+0.09$ [0.07, 0.12] averaged over all 26 layers and three tasks, layer-cluster interval; $+0.14$ over layers 9--22; $+0.10$ to $+0.18$ by task at layers 13--17); the wider Gemma~2 dictionary raises it by $+0.03$."

and in the appendix sparsity bullet add "average over all 26 layers, including shallow layers where capture is near 1".

**5. Random-null paragraph numbers.** Replace "(pair-bootstrap intervals up to $[-5.6,+10.9]$)" with "(pair-bootstrap intervals as wide as $[-12.8,+17.3]$)". Also the stored random-null capture (0.680 g3, 0.753 g2, medians 0.74, 0.76) is not reported; it is uninformative as stated, so keep omitted, but "does not carry the task effect" is fine.

**6. Ratio-stability sentence (main.tex line 76).** Numbers correct. Add "Gemma 3 (at most 0.055)" or write "at most 0.055 wide". Note that "22 standard errors" is a per-cell test of the mean true effect, not of the ratio's stability; acceptable.

## Reproducibility
extra_analyses.py needs the runs dir argument and relative path `paper_artifacts/tables/` (run from repo root); runs/ P66/P67 parquet are not in the repo. Document the origin (runs.zip / release artifact) in the appendix pointer, or the A and B rows cannot be regenerated by a reader.
