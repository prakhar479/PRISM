# ladder: information-ladder deep dive (agent "ladder")
Data: analysis/batch5_g3 (P50, P53), batch5_g2 (P51, P52, P54), batch3_repair2 (P34, P36, P27). Fidelity from runs/PF of x4, x5n, x7, x8b. Dedup: P34/P27/P36 duplicate P50/P51 cells (replicate cap diffs <0.05), so the regressions use 58 unique lin cells. Cell-level values are not independent across layers within a task.

## Findings
1. capture_after vs capture_before, lin, OLS with cell bootstrap (2000 draws), n=58 pooled: slope 0.56 [0.42, 0.72], intercept 0.61 [0.50, 0.71]. This is partial pull toward ~1, not a constant add. Per group (slope [95% CI]):
   - G3-1B entity_track n=12: 0.64 [0.39, 1.03]; int 0.53
   - G3-1B people_cities n=12: 0.83 [0.39, 1.31]; int 0.41
   - G3-1B ioi_control n=12: 0.42 [0.12, 0.76]; int 0.74
   - G2-2B entity_track n=6: 2.55 [-0.13, 5.20] (unstable, 6 points)
   - G2-2B people_cities n=6: 0.00 [-0.38, 0.47]; cap_after ~1.02 regardless of cap_before
   - G2-2B add_chain n=6: 0.16 [-0.49, 2.92]
   - G3-1B-IT refusal n=4: not estimable
   Mean cap_after is 0.94 to 1.08 across groups. For dcapture: slope on deficit 1-cap_before is 0.44 [0.29, 0.58] (r=0.56), on gap_b 0.29 [0.10, 0.46] (r=0.37).
2. Residual deficit after lin (cap_after, Gemma 3 1B, small L0):
   - entity_track: L7 1.02, L9 0.99, L11 0.91, L13 0.88, L15 0.83, L17 1.08, L20 1.25, L22 1.24
   - people_cities: L7 0.95, L9 0.92, L11 0.83, L13 0.81, L15 0.80, L17 0.97, L20 1.16, L22 1.27
   The mid-depth dip (L11-15) is only partly flattened: the dip is about 0.15-0.2 below the shallow and late-layer values after lin, versus about 0.5 before. Late layers (L20-22) overshoot above 1.
3. Dictionary properties (fidelity from PF, matched to all 58 cells):
   - Big L0 (~122) vs small (~21) at the same layers, entity_track dcap: L11 0.15 vs 0.31, L13 0.19 vs 0.35, L15 0.28 vs 0.44, L17 0.15 vs 0.25. So the denser dictionary needs less repair at every layer.
   - Across all 58 cells: dcap vs L0 r=-0.36 (slope -0.001 per feature), vs fvu r=+0.32, vs eps_over_x r=0.00, vs ce_delta r=+0.32. None is strong; the L0 effect is confounded with width and with P50 vs P52 being different runs.
   - P54 (65k) vs P51 (16k), G2-2B: dcap is slightly smaller at 65k (mean 0.25 vs 0.28 over matched layers) but the difference is within noise.
4. CE: corr(dcap, ce_p - ce_l) = 0.24, n=58. Gain tracks fvu/ce weakly (slope 0.57 per unit fvu, r=0.32). This is not clean evidence that lin's gain is specific to U. The rlin control gives about zero dcap and linxh gives negative dcap (-0.03 to -0.14), consistent with lin being a specific correction, but the 1-to-1 fvu relation is only moderate.
5. Heterogeneity: cells with dcap < 0.15 are shallow (G3 entity L7 0.12, G3 ioi L7 0.15, G3 people L7 0.18, G3-IT refusal L7 0.11 and L22 0.11, G2 add_chain L6 0.05). Small gap is the common cause: base gap < 0.05 in those cells. Early layers have little gap to close.
6. Rank / oracle (P34/P36, 13 cells, mean over cells): plain cap 0.67 at the Gemma 3 mid layers. Oracle projection of the true error: fis/var/wsens k=32 gives 0.68/0.69/0.68 (almost no gain); var k=128 0.73; var k=512 0.84; k=1152 1.00. Lin reaches ~1.00 mean. So lin's closure matches a rank of roughly 1000 oracle directions, not a small rank-r correction. No info.json for addons was found, so the rank was not checked directly.

## Inconsistencies / red flags
- cap_after > 1 in 30+ of 58 cells (up to 1.29). A capture above 1 means the repaired feature write-back beats the full write-back. That breaks the meaning of capture as a fraction of the causal state. Either the denominator is noisy or lin is adding something unrelated to U. Late layers (L20-24) show this most.
- Negative or near-zero gaps (gap_b < 0.05) make capture a ratio of small numbers. Several cells have gap_a < 0 (P51 L24 entity -0.74, P50 L22 -0.32).
- thr rows also exceed 1 (e.g., 1.35 at L11).
- zlin matches lin almost exactly (algebraic equality, known design flaw), so it is not an independent control.
- Replicate runs (P34 vs P50) agree within 0.05 on capture, but the replication dropped the regression n from 74 to 58.

## What would strengthen or overturn the claims
- Report capture with the gap-normalized deficit, and drop or flag cells with base gap < 0.05.
- Bootstrap over layer blocks (3-layer blocks) for the depth profile. Effective n is about 4-5 per task, not 12.
- Show that lin's gain beats an fvu-matched random dictionary (the most direct test of "better reconstruction" vs specific U).
- Test on a held-out task variant to rule out lin learning task-relevant structure from the same prompts.

## Suggested experiments
1. Gemma 3 1B, L13 and L15 small-L0, entity_track: lin fitted on a generic text set vs fitted on the 2nd/3rd prompt distribution. Expect the gain to stay if it is a generic correction.
2. Gemma 3 1B, L15 small, people_cities: a fvu-matched non-U random dictionary, to test whether dcap tracks fvu alone.
3. Gemma 3 1B, L20-22: cap_after above 1 check, recompute capture with full-residual denominator; expect overshoot to vanish if it is a denominator artifact.
4. Gemma 2 2B, 65k vs 16k at L12 and L18: same lin, 3 seeds, to test the width effect with n>6.
5. Rank check: lin with rank r in {4, 8, 16, 32} along U-orthogonal directions; expect a saturating curve if lin is a low-rank correction.
