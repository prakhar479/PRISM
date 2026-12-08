# Agent "depth": atlas and depth structure (G3 = Gemma 3 1B: P20, P22, P28; G2 = Gemma 2 2B: P21)

Sources: analysis/batch2_atlas/atlas_cells.csv (P20 16k big/small, P22 refusal x 3 estimators, P28 grid), analysis/batch4_atlas2/atlas_cells.csv (P21), atlas_layer_metrics_P20.csv, atlas_replicates.csv. Scripts: scratchpad/swarm/depth_work/an.py, an2.py (re-derived from the CSVs; nothing in the repo was edited). "CI" = 2.5/97.5 percentiles of the bootstrap named in each item.

## Findings

1. Re-derivation: layer-level capture in atlas_layer_metrics_P20.csv equals the mean over tasks and L0 variants of atlas_cells.csv (max abs diff 0.000). Reproduces. n=26 layers.

2. G3 dips (P20, 16k big/small averaged, 26 layers): minimum at depth d=layer/25:
   entity_track L15 (d=0.60), min 0.429, outer-third median 0.899, dip 0.470 = 21x seed SD at the minimum (0.023);
   ioi_control L13 (d=0.52), min 0.606, outer 0.900, dip 0.294 = 24x (SD 0.018);
   people_cities L15 (d=0.60), min 0.496, outer 0.891, dip 0.395 = 35x (SD 0.013).
   Leave-one-3-layer-block-out argmin ranges: entity 0.56-0.60, ioi 0.52-0.68, PC 0.44-0.60. The shape is a V: entity goes 0.43 (L15) to 0.87 (L19), so this is a dip with recovery, not a monotone decline. Dip is far above seed noise. Claim "G3 has a mid-depth dip": SUPPORTED for these 3 tasks, 16k only.

3. G2 "late decline" (P21, 16k+65k averaged, layers 2-24 even only, 12 points): minima at d=0.88 (add_chain, min 0.781, dip 0.141 = 13x SD), d=0.80 (ioi, min 0.647, dip 0.136 = 24x), d=0.96 (PC, min 0.596, dip 0.171 = 29x). Entity_track has a mid-depth minimum at d=0.56 (L14, min 0.766, dip 0.089 = 7.6x SD).
   Assessment: the three late minima sit on the grid edge. Layers 0, 1 and 25 are absent, so "monotone late decline" cannot be told apart from "dip that recovers at L25". The claim "Gemma 2 has no mid dip" is wrong for entity_track (its mid dip is 7.6x seed SD, LBO range 0.48-0.56). Claim status: PARTIAL. The late-edge minima are real in the data, their interpretation is grid-limited.

4. Monotone-vs-dip test: NOT established. My first attempt (residuals of a linear fit, block-bootstrapped) was invalid, since the dip inflates the null residual variance; I dropped it. No valid formal test exists yet. A seed-level bootstrap (atlas_capture.csv has per-seed rows) is the fix.

5. P22 refusal (G3): the dip claims rest on 1-2 seeds. das1v2_kl has 2 seeds (argmin L12, d=0.48, min 0.734, dip 0.212); das4v2_kl has 1 seed (argmin L12, min 0.773, dip 0.170, "seed sd 0.000" is not noise); diffmean has 0 DAS seeds at layers 0-5 and 12 NaN capture cells (ATLAS.md: L10 min 0.558, dip 0.365, but the outer median is computed on layers 6-25 only). "3 of 3 tasks have a dip -> GO" is NOT supported at the stated strength. Only das1v2 has a seed-noise estimate.

6. Variance decomposition, cell level, partial R2 (permutation p: task/L0 permuted within layer, L0 permuted within layer x task; 300 perms; exchangeability assumption, anti-conservative for depth terms):
   G3 P20 (n=156; task x L0 x layer): layer 0.281; task 0.027 (p=0.003); L0 0.006 (p=0.007); task x L0 0.006 (p=0.24); L0 x depth 0.027 (p<0.001).
   G3 P22 (n=144): layer 0.357; est 0.010 (p=0.08); L0 0.003 (p=0.13); est x L0 0.011 (p=0.31); L0 x depth 0.033 (p=0.007).
   G2 P21 (n=96): layer 0.251; task 0.132 (p<0.001); width 0.002 (p=0.11); task x width 0.005 (p=0.36); width x depth 0.001 (p=0.80).
   Depth is the dominant factor (25-36% of variance). L0/width are significant but explain under 1%.

7. Capture vs feature-only gap (gap_feat_A_errB_nldr) and flip (gap_feat_A_errB_flip), per cell (atlas_cells.csv):
   P20 pooled Spearman: gap -0.77, flip -0.65, full_nldr +0.17. Within-layer mean rho(capture, gap) = -0.67, 3-layer-block CI [-0.79, -0.55] (26 layers, 6 cells each).
   P21 pooled: gap -0.81, flip -0.65, full_nldr +0.34. Within-layer rho -0.44, CI [-0.67, -0.22] (12 layers).
   REDUNDANCY: gap = full_A_nldr - feat_A_errB_nldr, and full_A is about 1, so gap is essentially 1 - feat_A_errB. Capture also has pooled rho +0.77 with feat_A_errB (P20). The gap is therefore not an independent check on capture.
   DECOUPLING, where they disagree:
   (a) G3 L23-L25: gap is 0.023, 0.007, -0.054 while capture stays 0.82-0.89. The whole-state loss is ~0 but the along-U capture is still 0.15-0.2 short of 1.
   (b) G2 L22 to L24: flip rises 0.075 to 0.195 while capture is flat (0.757 to 0.765). Decision-level loss doubles at the last layer that capture does not register.
   (c) Same gap, different capture across models: G3 L13 gap 0.264 gives capture 0.593; G2 L18 gap 0.188 gives capture 0.748. Capture is not a fixed function of gap across models.
   (d) Denominator: full_nldr varies by (task, layer) (P21 range 0.29-0.97; P20 range 0.44-0.79). Within-layer rho(capture, full_nldr) = +0.27, CI [0.03, 0.50], perm p=0.002 (P20). The denominator matters. G2 entity L18 has full = 0.291 with capture 0.80.

8. Width and L0 effects (paired within task x layer; CIs from cluster bootstrap):
   P28 (4 layers x 3 tasks x 9 cells; 12 clusters): 65k-16k = +0.040 [0.015, 0.061]; 262k-16k = +0.071 [0.047, 0.097]; L0 small-big = -0.106 [-0.149, -0.062], by layer L7 -0.03, L13 -0.19, L17 -0.15, L22 -0.06; L0 medium-big = -0.039 [-0.060, -0.020].
   P20 (16k only; 78 pairs; 9 three-layer blocks): big-small = +0.091 [0.054, 0.126]; early L0-8 +0.030 [0.009, 0.049], mid L9-16 +0.148 [0.112, 0.198], late L17-25 +0.101 [0.067, 0.129].
   P21 (48 pairs; 12 layer clusters): 65k-16k = +0.033 [0.023, 0.044]. L0 slope per doubling within width = 0.004 [-0.04, 0.09], not identified (L0 and width are collinear in P21's design).
   Also: ATLAS.md's "P20 width 16k -0.000" is a trivial zero (P20 has only 16k), not a test.

9. "Sparsity > width" (P28 only): |L0 small-big| = 0.106 vs |262k-16k| = 0.071. The point estimates favour sparsity, but the paired contrast was not computed and the CIs overlap. L0 labels are within-width relative (the CSVs carry no L0 values for P20/P28). In P21, width and L0 cannot be separated. Verdict: NOT ESTABLISHED. Also, the P28 width effects (0.04-0.07) are near the dictionary noise floor (atlas_replicates.csv: median |diff| 0.031, max 0.232, 24 pairs).

10. Common normalised-depth curve (G2 curve vs G3 curves interpolated to G2's layers, Pearson r over 12 points):
    entity_track(G2): vs G3 entity 0.55, ioi 0.53, PC 0.86. ioi_control(G2): vs entity 0.18, ioi 0.25, PC -0.26. people_cities(G2): vs entity 0.34, ioi 0.48, PC 0.11. add_chain(G2): vs entity 0.39, ioi 0.34, PC 0.20.
    Task-matched correlations are not consistently the best. G2 entity matches G3 PC best. Argmin depths: G2 0.56 / 0.80 / 0.88 / 0.96 vs G3 0.52-0.60. NO common curve is supported. Depth-matching works only for entity_track in the minimum location.

11. Metric prediction across depth (P20 layer means, n=26; circular-shift null over all 25 shifts; CI from 3-layer block bootstrap):
    gap rho -0.85 [-0.98, -0.48], shift p=0.08; splice_over_noise -0.81 [-0.94, -0.41], p=0.08; recovered_mean +0.41 [-0.37, 0.81], p=0.60; fvu -0.47 [-0.93, 0.29], p=0.52; ce_delta -0.42 [-0.83, 0.40], p=0.56; l0 -0.37, p=0.60; eps_over_x +0.21 [-0.43, 0.65], p=0.84.
    NOTHING beats the circular-shift null at p<0.05. The top two (gap, splice_over_noise) reach p=0.08 with n=26 but effective n about 9.
    Within layer (P20 cells): capture vs feat_A_errB rho +0.67 (near-tautological, see 7); vs gap -0.67, vs flip -0.50 (both averaged over layers; permutation null mean is ~0, so |rho| is significant, p<0.01 two-sided; the script's one-sided p=1.0 is a sign error and is not a result).

## Inconsistencies / red flags
- P22 seed counts: das4v2 n_seeds=1; diffmean 0 seeds at layers 0-5 and NaN capture at 12 cells. ATLAS.md's "seed sd 0.000" and the "3/3 GO" rest on this.
- ATLAS.md H4 "P28 per dictionary: eps_over_x predicts better (within-layer rho -0.86)": 4 layers x 9 dictionaries. The per-dictionary metric table is not in analysis/batch2_atlas, so I could NOT re-derive it. Unverified.
- ATLAS.md "P20 per dictionary GO (splice_over_noise)": same problem, not re-derivable; the layer-level version is p=0.08.
- gap is 1 - feat_A_errB; capture also uses feat_A_errB. Presenting gap as corroboration of capture double-counts one measurement.
- G2 grid: even layers 2-24 only. "Late decline" and "no clear dip" classifications depend on edge points that the grid cannot resolve.
- Model is confounded with SAE release (Gemma Scope 2 1B vs Gemma Scope 2B), L0 labelling, and task set (add_chain is only in P21; entity/IOI/PC are shared). Any "G3 vs G2" difference is not attributable to the model alone.
- Dip rule: "in middle third" uses depth cutoffs 1/3 and 2/3. The G2 add_chain and PC minima are classified "no clear dip" only by that rule, while their dip sizes (0.14, 0.17) are comparable to the G3 ones (0.29-0.47 is 2-3x larger).
- Permutation p-values in item 6 assume layer-exchangeable cells; the depth-linked terms (L0 x depth) are likely overstated.
- Capture > 1 at layer 0 (entity 1.003): feature-only beats full write-back, which means the ratio is unstable where the denominator is small (see 7d).

## What would strengthen or overturn the paper's claims
- G3 mid dip: overturned if seed-level bootstrap (atlas_capture.csv per-seed rows) makes the L13-15 minimum not significantly below the L19-23 plateau. Currently it holds with a large margin (21-35x seed SD).
- G2 late decline: strengthened by L0, L1, L25 and odd layers. If capture rises at L25 for PC/add_chain, the "late decline" becomes a late dip.
- Sparsity > width: needs a paired contrast (L0 effect minus width effect, CI) at matched dictionaries, using actual L0 values.
- Decoupling (7b): if flip rate tracks capture in G3 too, the G2 L24 flip jump is a finding; if not, capture is not a decision-level quantity.

## Suggested experiments (max 5)
1. P22 refusal, DAS seeds: rerun das8 with >=3 seeds for all 26 layers (diffmean has no seeds in layers 0-5). Prediction if the dip is real: argmin stays at L10-15 and dip stays >3x seed SD. Null: the dip disappears.
2. P21 grid: add layers 0, 1, 3, 5, ..., 25 for entity/IOI/PC/add_chain. Prediction for a late decline (monotone): min at L24-25 with no rise at L25. Prediction for a dip that recovers: capture rises at L25 by more than 0.05.
3. Decision-level metric per layer for both models (flip rate on the task's own output, not the NLDR gap). Prediction if capture is a good decision proxy: flip peaks where capture dips (G3 L13-17, G2 L22-24). Divergence at G2 L24 (flip 0.195, capture flat) would show capture misses late decision loss.
4. Matched-dictionary width x L0 sweep on Gemma 2 (fix layer, sweep L0 at 16k and 65k with actual L0 recorded). Prediction for "sparsity > width": the L0 slope at fixed width exceeds the width gap at fixed L0, as P28 suggests (0.106 vs 0.071).
5. Denominator control: report absolute feat-along-U NLDR loss (not the ratio) alongside capture for every cell. Prediction if the dip is real: the absolute loss rises at L13-17 in G3, not only the ratio. If the dip comes from small full_nldr, the absolute curve will be flat.
