# Cross-experiment consistency (agent "consistency")

Scope: same (task, layer, dictionary) cells measured in several experiments. Scripts and pair tables are in the swarm scratchpad (cons_load.py, cons_pairs.py, cons_base_pairs.csv, cons_addon_pairs.csv, cons_gain_pivot.csv, cons_fid_pairs.csv). Tool-call budget was exceeded, so the fidelity comparison is incomplete (see Red flags).

## Findings

1. **Base capture, same cell in different experiments (exact same SAE string).** 150 cross-experiment pairs. Median |diff| 0.005, max 0.057. No pair exceeds the 0.07 flag. Largest: refusal L7 small, P22 vs P53 (0.835 vs 0.892, n_pairs 150; P22 has 2 estimator rows per cell, see 9). n = 150 pairs, but many are identical copies (see 4), so the effective number of independent comparisons is much smaller.
2. **Add-on (`lin` etc.) capture, same cell and addon.** 82 pairs, median |diff| 0.000, max 0.047 (P34 vs P50 `lin`, OT L7 small: 1.067 vs 1.020).
3. **Gap is identical across all experiments** for every shared cell (max |diff| 0.000 in both tables, 150 + 82 pairs). The gap column is computed once and copied, so the "gap within 0.05 across runs" check is vacuous. It is not independent evidence.
4. **Most cross-run "pairs" are copies of the same run directory.** The same run hash appears under x3, x6, x8b, x1/x1b, x3a, x5n, x7 (e.g. PG 1ad198c6c124 and PF 2104ac6092e6 appear 3-5 times). Deduplicated by hash, there are 11 distinct gain-probe runs and 24 distinct PF fidelity runs. Any statistic that is not deduplicated overstates agreement.
5. **Largest real discrepancies (distinct runs, same dictionary string, Gemma 3 1B small L0 unless noted):**
   - OT L7 small: P20 0.914 (capture_sd over DAS seeds 0.003), P34 0.955, P50 0.904. P34-P50 = 0.050, P20-P34 = 0.041. This is more than 10x the within-run seed SD, so it is not explained by DAS seed noise. gap identical (0.0275).
   - OT L15 small: P20 0.370, P34 0.372, P50 0.393 (0.023). P20 capture_sd 0.023.
   - PC L11 small: P20 0.457, P50 0.483 (0.025). PC L11 sd 0.008.
   - OT L15 big: P20 0.488 vs P52 0.515 (0.028). Same SAE string, different dense-dictionary run (P52).
   - Gemma 2 RS (add_chain) L18 16k_l074, same n_pairs 150 and gap 0.1235: P21 0.776, P23/P25/P27/P36 0.753, P51 0.785. P51 vs P27 = 0.032.
   - Gemma 2 RS L6 16k_l070: P21 0.935, P25 0.968, P51 0.965 (max 0.033).
   - P28 vs P20 "L13 big" (0.660 vs 0.733, diff 0.073) and "L22 small" (0.767 vs 0.797) are NOT reruns: the dictionary names differ (`L13_gs2_1b_L13_16k_big` vs `..._all_L13_...`) and the gap differs (0.098 vs 0.074). Treat as different dictionaries. Do not count them as a consistency failure.
   - Within-run agreement is good where the dictionary is identical: P26 vs P28 medium L13 (0.617 vs 0.601, 0.016); P26 vs P28 medium L17 (0.852 both); P23/P25/P27/P36 base at Gemma 2 L12 and L18 (identical to 3 d.p.).
   - No `lin` discrepancy > 0.05 except P34 vs P50 at OT L7 (0.047).
6. **Gain probe (gamma_whole, group `all`, small 16k).** P30 run 1ad198c6c124 (commit 6d4d6883) and P50 GP run 61bebb3134e4 (commit 0b63ff9b) agree to 3 d.p. at every shared PC, OT and IOI layer (L3, 7, 9, 11, 13, 15, 17, 20, 22). The PG run 1d2cc026c4b0 agrees with 1ad198 at the layers both cover (L3, 12, 16, 18). Placebo run eeb6cc344867 (PC only, commit 6d4d6883) reproduces the placebo column of G3_placebo_gain.csv.
7. **Apparent gamma discrepancy at PC L22 (0.543 vs 0.379, diff 0.164) is a grouping artifact, not a rerun disagreement.** The 0.379 value is the placebo pair set (G3 placebo column, L22 = 0.379) filed under the same dict key as the real set (0.543). Any analysis that groups gain rows by (task, layer, dict) without the pair set will show this.
8. **Fidelity (ce_delta, fvu) across PF runs.** The raw comparison (11,257 pairs) showed zero differences, but those pairs are dominated by copies of the same hash (see 4), so it is uninformative. I did not finish the deduplicated comparison of distinct PF hashes. Not verified.
9. **Atlas estimator rows (P22).** Each P22 cell has three rows: das1v2_kl (n_seeds 2), das4v2_kl (n_seeds 1), and diffmean (capture NaN, n_seeds 0). The DAS capture within P22 differs by up to 0.06 between estimators (L0 big: 0.960 vs 1.022). This is inconsistent with the "3 DAS seeds" claim for refusal.

## Explanations (manifest and config check)

- Checked manifests: P30 (ce578c7 / 1f5ee91ae095), P34 (b5de8a0 / 09708db6a985), P27, P36 (b5de8a0), P50 (0b63ff9 / eb1d146ea8c3), P51 (c022198 / a2d3f8e4a337), P53 (c3b3fa04ea9d), P35 (ce578c7). All have n_train 300, n_test 150, seed 0, fit_filter `f_pilot`, filters [1], random_seeds 5, noise_seeds 1, max_batch_size 64. **Pair filter and n_test are NOT the cause** of any discrepancy checked.
- Commit differences: between b5de8a0 (P34, P27, P36) and 0b63ff9 (P50) `harness/dicts.py` (+59 lines) and `harness/run.py` (+31) changed. These touch dictionary loading and the run path. This is the most plausible code-level cause of the OT L7 0.05 gap (P34 vs P50), and it should be tested directly. P20 ran at df26a40f (HEAD, batch 2), a third commit.
- Gemma 2 P21 appears as two run hashes: 0edd1a9ba750 (commit 2ff8a78c, from the batch-2 x1 run) and 7b89f4dab5dc (commit c0221980). I could not determine which one produced analysis/batch4_atlas2/atlas_cells.csv. The 0.776 vs 0.753 RS L18 difference may be the two P21 runs.
- Seed noise cannot explain the OT L7 gap: the within-run capture_sd is 0.003 at that cell.
- The `n_pairs` column means different things in different tables: 450 for entity_track in P20/P21/P28/P50 and 150 for IOI/PC/RS, while every manifest has n_test 150. 450 is probably 3 seeds x 150 pooled. Not documented; the pair-level CIs in the catalogue depend on which is meant.

## Headline numbers in docs that do not reproduce

Checked against analysis tables and G3_placebo_gain.csv / ladder CSVs:

- **S24 (FINDINGS_CATALOGUE A4):** "placebo within 0.07 of the real value at 11 of 13 layers". From G3_placebo_gain.csv, |diff| <= 0.07 holds at **8 of 13** (L3, 9, 11, 12, 13, 15, 16, 17). Fails: L7 0.126, L14 0.101, L18 0.149, L20 0.137, L22 0.164. The G3 `verdict` column also does not follow the 0.07 rule: L18, L20, L22 (|diff| 0.14 to 0.16) are labelled "generic", while L7 and L14 (0.13, 0.10) are "answer-specific". The verdict rule must be stated.
- **S45 (A6), Gemma 2 minima:** actual per-task minima over the 16k and 65k rows: OT 0.751 at L14 (16k) (doc says 0.77, which is the mean of 16k and 65k); IOI **0.583 at L24** (doc says L20, 0.65: wrong layer and value); RS **0.748 at L22 16k** (doc says 0.78, which is the mean of 16k and 65k); PC 0.594 at L24 (doc 0.60, ok). Overall range 0.583 to 0.993 (doc 0.58 to 0.99, ok).
- **S40 (A6), `lin` capture change:** Gemma 3 (P50, 24 cells) d_lin range is 0.115 to 0.518 (doc says +0.12 to +0.54). The "+0.35 at L13" claim holds for OT (0.348) and PC (0.342) but not IOI (0.518). `linxh` range is -0.153 to +0.002 (doc says -0.14 to 0.00). Gemma 2 (+0.05 to +0.45, actual 0.048 to 0.452), 65k (+0.13 to +0.39, ok), denser Gemma 3 (+0.15 to +0.28, actual 0.146 to 0.281), refusal L12 +0.53 (actual 0.527) and L16 +0.19 (actual 0.188) all reproduce. The 50-of-58 X count in C7 / S40 reproduces exactly.
- **C1 / atlas refusal "3 DAS seeds":** not supported for P22 (see 9).
- **S38 "156-cell atlas" (P20):** 52 cells x 3 tasks = 156, ok. The same 156 count for P22 is 52 x 3 estimators, not cells.
- Not checked (out of budget or no table in the repo): S25/S31 closure values, S33/S46 (P40 capture, no table), S39 (pair-level), S41 (PF values), S43 (gamma_U rho values), CLAIMS C9 capture ranges.

## What would strengthen or overturn the paper's claims

- Rerun OT L7 small (Gemma 3) at one commit with the P20 config. If the result is 0.91 (P20) rather than 0.955 (P34), the atlas capture is fine and P34 is the outlier. If the spread persists at one commit, the non-determinism is in the DAS fit and the per-cell error bars need to be widened.
- Re-measure Gemma 2 RS L18 16k at one commit (c0221980) to settle P21 0.776 vs P25/P27 0.753 vs P51 0.785.
- Replace the placebo verdict rule with an explicit threshold and report the count (8 of 13, not 11 of 13).
- Gap values are copies in every table; a genuinely independent gap rerun is needed before any cross-run gap claim.

## Suggested experiments (max 5)

1. Task OT, Gemma 3 small L0 16k, layers 7 and 15. Rerun P20 and P34 configs at commit 0b63ff9 with 5 DAS seeds. Outcome: if the 0.04 to 0.05 gap persists at a single commit, it is the DAS fit or batching, not the code change; if it vanishes, the commit diff in harness/dicts.py is the cause.
2. Task RS, Gemma 2 16k, layer 18, add-on none. Rerun P21 with both run hashes (0edd1a9ba750 and 7b89f4dab5dc). Outcome: distinguishes a P21 run-to-run difference (about 0.02) from a DAS-seed effect.
3. Task PC, Gemma 3 small, layers 7-22, gain probe. Recompute S24 with a 0.07 threshold on the whole placebo set and report the fraction (currently 8 of 13).
4. Task refusal, Gemma 3 1B-IT, layers 7 / 12 / 16 / 22. Rerun P22 with 3 DAS seeds under a single estimator. Outcome: resolves the 0.06 estimator spread (0.96 vs 1.02 at L0) and the NaN diffmean rows.
5. Fidelity, all dictionaries in P30/P50/P34 PF runs. Deduplicate by run hash and compare ce_delta and fvu per dictionary. Outcome: a real test of whether fidelity metrics are reproducible across runs (not done here).

## Red flags

- Copied run directories: the same run hash appears under several results folders with different commit labels (e.g. ebebd0033664 under commits 6fe0210b and 4a2bf1ac). Dedupe by hash in every aggregate.
- Gap column copied, not re-measured (identical to 6 d.p. in every shared cell).
- P22 refusal atlas: NaN diffmean rows and estimator-split rows; "156 cells" counts estimators.
- Grouping gain rows by (task, layer, dict) mixes real and placebo pair sets (PC L22: 0.543 vs 0.379).
- The n_pairs convention (450 vs 150) is undocumented.
- The P21 analysis table's source run hash is not recorded.
