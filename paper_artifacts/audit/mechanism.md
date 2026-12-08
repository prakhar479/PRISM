# Mechanism synthesis (agent "mechanism")

Scope: combine gain probe (x7 PG runs P50/P53 Gemma 3; x8b PG runs P51/P52/P54 Gemma 2), ladder tables (analysis/batch5_g3, batch5_g2), position-resolved capture (analysis/batch3_mechanism/G1_position_capture.csv), pair-level shortfall (pair_level_shortfall.csv), oracle/repair cells (analysis/batch3_repair2/repair_cells_P34.csv), catalogue S16/S24-S26/S31-S44. Read-only. n and CIs below are from the tables unless marked "not recomputed".

## Findings

1. **The gain probe's "all" group is 89 % context rows.** For OT L15 (x7 run 61bebb3134e4, gain_probe.csv) n_rows = 3727 ctx + 450 last; dx_energy_share(last) = 0.001. So `gamma_U / cos_U / length_U` in group `all` (the G10 table) are context-row statistics. The final-token row is a separate, small-energy statistic. Source: runs/PG/61bebb3134e4/gain_probe.csv, groups all vs last.
2. **OT, Gemma 3 L15, group all:** gamma_whole 0.999, gamma_U 0.993, cos_U 0.996, length_U 0.996, capture 0.39 (G10 table, mean of 3 DAS seeds). Along-U is not attenuated in the ctx rows, so a linear shrinkage along U does not explain the OT dip.
3. **OT, Gemma 3, group last (n = 450 pairs per layer, same runs):** cos_U tracks the dip. L7 0.56, L9 0.68, L11 0.73, L13 0.53, L15 0.43, L17 0.97, L20 0.98, L22 0.97. Capture (all) over the same layers: 0.90, 0.78, 0.61, 0.53, 0.39, 0.84, 0.84, 0.80. Rank correlation over these 8 layers was not computed; by eye it is positive, but n = 8 layers, so treat as descriptive. gamma_U(last) L15 = 0.31, length_U(last) = 0.49.
4. **Pair-level keep is abrupt at the OT dip.** Share of pairs keeping >= 70 % of the subspace effect (pair_level_shortfall.csv, OT, n = 450): L13 0.16, L14 0.16, L15 0.09, L16 0.86, L17 0.85. Median pair ratio: L15 0.33, L16 0.89. Mean_full / mean_feat at L15: 0.56 / 0.21. Pooled gamma ~1 while the median pair keeps one third of its effect means the pooled slope is dominated by a few high-energy pairs or rows.
5. **Position-resolved capture (G1, Gemma 3 1B small L0, mean of 3 seeds):** at mid-depth full_last NLDR is ~0 (|full_last| <= 0.02 for OT and PC at L3-16), so capture_last is ill-defined there (values -0.83 to 1.84; capture_ctx = -9.3 at PC L18 because full_ctx ~0). capture_all equals capture_ctx to two decimals at L3-16 (OT L15: all 0.37, ctx 0.37, last 0.43). The causal effect of the full write-back at L3-16 lives in context rows; the last row takes over at L17-22 (full_last for OT: 0.26 at L17, 0.60 at L18; for PC: 0.60 at L17, 0.66 at L18).
6. **Switch decomposition (x7 P50 gain probe, group all):** OT L15 gamma_both 0.003, gamma_switch 0.996, switch_energy_share 0.996; OT L7 0.08 / 0.89; OT L13 0.001 / 0.988. The reconstructed difference is carried by latents that switch on or off between A and B. gamma_nothr (thr0 column) overshoots: OT L15 1.27, OT L13 1.12. Matches S26.
7. **Ladder (dcapture, rank-8 DAS, 3 seeds).** Gemma 3 P50 (16k small) OT L15: lin +0.44, rlin -0.00, linxh -0.06, clin -0.05, thr75 +0.23. Gemma 3 P50 PC / IOI at mid-depth: lin +0.2 to +0.5, clin and linxh negative at nearly every layer (clin -0.03 to -0.25, linxh -0.04 to -0.20). Gemma 3 P52 (16k big L0): lin +0.15 to +0.28 at L11-17, linxh -0.06 to -0.14, clin -0.04 to -0.50. Gemma 2 P51 (16k): lin +0.05 to +0.45, linxh and clin within -0.12 to +0.01 (P51 PC L12-18: linxh -0.01 to -0.02). Gemma 2 P54 (65k): lin +0.13 to +0.39, linxh within -0.05 to +0.04. Sign pattern holds across all ladder tables; the lin-vs-linxh contrast is the robust part.
8. **lin repairs the last-token row too (group last, OT L15):** gamma_U 0.31 -> 0.69, cos_U 0.43 -> 0.76, length_U 0.49 -> 0.85. clin: gamma_U 0.24, cos_U 0.37. linxh: gamma_U 0.28, cos_U 0.43. Lin also overshoots the ctx rows (group all, L15 length_U 1.41, gamma_U 1.18) yet capture rises by +0.44, so the ctx gamma is not the capture metric.
9. **Gamma-capture relation is object-tracking specific.** Gemma 3 PC and IOI: Spearman(capture, gamma_U) 0.93 and 0.90 (n = 8 layers, block CIs wide). OT: -0.67 (S43). Gemma 2 P42 / P51: Spearman(capture, gamma_U) 0.92 / 0.97 (S43).
10. **Oracle and repair cells (P34 / P36, S32):** the true-error oracle on the top-variance k = 512 directions closes 0.09 at L13-15 on Gemma 3 (d = 1152), 0.21 / 0.27 on Gemma 2 (d = 2304, k = 512). Label-free predicted subspaces at k = 8-32 close <= 0.06. Repair is not a low-rank direction problem at these k.
11. **Sparse expressibility (S44, gain atom_* columns, Gemma 3 P50):** atom_excess (r2_k5 - r2_rand_k5) for OT: L7 0.35, L9 0.31, L11 0.26, L13 0.21, L15 0.08, L17 0.14, L20 0.18, L22 0.14. Lowest at L15, but the recovery after L17 is much smaller than the capture recovery (0.39 -> 0.84). Spearman with capture 0.33 for OT (n = 8). Weak.
12. **Gemma 2 has no mid-depth OT dip** (S45, P21 atlas): OT minimum at L14 (0.77). Gemma 2 gamma_U tracks capture; the dip story is Gemma 3-specific.

## Mechanistic account (the one the data favour)

The causal task variable is carried by the dictionary as a set of on/off switches in the context rows, not as a magnitude. At mid-depth (L11-16 on Gemma 3), the answer-relevant difference between A and B sits in the context tokens, and JumpReLU thresholds decide, per row, which latents carry it (finding 6). The dictionary's codes drop the sub-threshold part of that difference. Linear regression on the codes (clin, linxh) cannot recover what is absent from the codes, so both are negative (finding 7). A ridge on x can, because x holds the difference (lin, finding 7-8). The loss is not a gain: along U the ctx rows are aligned and of the right length (finding 2). For PC and IOI, the energy-weighted gain happens to track capture, so the gain story looks true there, but for OT the pooled gain hides a per-pair switch that happens between L15 and L16 (finding 4). The final-token row is misreconstructed at L7-16 (finding 3) but carries little of the NLDR effect until L17 (finding 5), so it is a symptom of the same switch rather than the cause of the dip. From L17 the global-attention layer moves the effect to the last token, and the dictionary recovers.

This is a sketch, not a proof. Whether the lost part is sub-threshold (dead zone) or outside the dictionary span is untested: slin (sub-threshold pre-activations only) was not run (NaN in every ladder table).

## (a) Object tracking: gamma_U ~ 1, cos_U ~ 1, capture 0.37 at L15

A linear attenuation along U is excluded for the ctx rows, which carry 99.9 % of the energy: gamma_U 0.993, cos_U 0.996, length_U 0.996, and gamma_whole 0.999. What remains:

- **(a1) Row and pair heterogeneity with energy weighting.** The pooled gamma is an energy-weighted slope. The median pair keeps 0.33 of its effect at L15 and only 9 % of pairs keep >= 70 % (finding 4). The pooled slope is dominated by high-norm pairs or rows that are reconstructed well. Any row whose difference is small but causally important (for example the moved-entity row that attention reads) can be badly reconstructed without moving the pooled gamma. Test: recompute gamma per row and per pair, and weight rows by the final token's attention or by the NLDR gradient instead of by energy. If the attention- or gradient-weighted gamma falls to ~0.4 at L15 and stays ~1 at L16, this is the mechanism.
- **(a2) Downstream nonlinearity of the readout.** The effect is measured through NLDR, which passes through softmax attention at L16-17. A correct linear direction in the residual can still change attention scores when the key component is wrong. Linear gain on the residual does not see this. Test: compare the ctx-row effect with the attention-logit change in the L16-17 heads that read those rows.
- **(a3) Per-pair switch between L15 and L16.** The share of pairs with >= 70 % keep jumps from 0.09 to 0.86 in one layer (finding 4), which looks like a discrete, pair-specific event, not a smooth attenuation. Test: the per-pair distribution of effect ratios at L15 vs L16 (bimodal or unimodal shifted?). Per-pair data are in P30/per_pair.parquet (columns: logit_A, logit_B, lse, cand_logits, condition); I did not reduce these to ratios.

(a1) and (a3) are the same claim seen at different resolutions; (a2) is a separate mechanism that needs the attention logits.

## (b) Why lin repairs and clin / linxh do not

- lin = ridge of the error on x. The error eps = x - x_hat is an exact function of x, so lin can predict the error from x, including the part outside the codes. It also acts as a linear skip (x -> output), which is a different object from the dictionary.
- clin = ridge on the active codes. The active codes are zero on every switched-off latent. If the lost difference lives in latents that switch between A and B (finding 6: gamma_switch 0.996 at OT L15), the regressor literally cannot see it. The result is a capacity-free information deficit, which predicts no repair and a slightly negative change (observed: -0.03 to -0.25).
- linxh = ridge on the reconstruction x_hat = W_dec c + b. x_hat is a linear function of c, so linxh has the same information as clin. Observed: the same negative pattern. Two rungs with the same information give the same answer; this is the strongest argument in the data.
- Consistent with thr75 (OT L15 +0.23, about half of lin): lowering thresholds recovers part of the sub-threshold content.
- Caveats: (i) rlin is not a fidelity-matched null. It destroys the reconstruction (CE +1.4-1.5 nats, S40), so "rlin = 0" does not rule out a generic-norm effect. (ii) zlin is algebraically lin (S42), so it adds no information. (iii) lin raises ctx gamma to 1.18 and length_U to 1.41 at OT L15, so its capture gain is not a gain correction. Part of its effect may be the linear skip itself, which is not a dictionary property.

## Competing hypotheses (top 3)

**H1. Dead-zone / threshold information loss (JumpReLU).** The difference is carried by switching latents; the codes drop sub-threshold content.
- For: gamma_switch 0.99 vs gamma_both 0.003 at OT L15 (switch energy share 0.996); clin and linxh negative (codes cannot see sub-threshold content); thr75 +0.23 at OT L15; Gemma 2 thresholds explain 0.7 of the missing gain (S35).
- Against: removing thresholds overshoots on Gemma 3 (gamma_nothr 1.27 at OT L15), so the threshold is not the whole story; the gain at ctx rows is already ~1 with thresholds, so the dead zone does not produce a gain deficit in the pooled statistic.
- Discriminator: slin (sub-threshold positive pre-activations only, linear ridge). H1 predicts slin repairs like lin (~+0.4 at OT L15). A dictionary-free null (x-ridge restricted to the top-k principal directions of the sub-threshold part) that also repairs would indicate in-span information, not a threshold artefact.

**H2. Attenuation along U (shrinkage of low-variance directions).** The SAE shrinks the causal direction because it lies in low-variance directions.
- For: length_U 0.27-0.77 and gamma_U 0.38-0.92 for PC and IOI on Gemma 3 and Gemma 2 (S24, S43), with Spearman 0.90-0.97 against capture; the scalar gain fitted on generic text does not help (S25), which is what a calibration error would give.
- Against: for OT, gamma_U and length_U are ~1 at L7-17 while capture dips (finding 2); a fitted or oracle scalar gain on OT would fail; per-dimension and matrix gains did not help (S25).
- Discriminator: oracle per-pair scaling of the along-U difference, using the true per-pair gain, on PC, IOI and OT. If capture recovers to ~1 for PC / IOI but not OT, shrinkage is task-specific and OT has a different cause (a1 or a2).

**H3. Row heterogeneity and downstream nonlinearity (the OT exception).** The readout of context rows through attention at L16-17 depends nonlinearly on which rows carry the difference, so a linear slope over energy-weighted rows does not predict the per-pair effect.
- For: pooled gamma ~1 but median pair 0.33 at L15 (finding 4); per-pair keep jumps 0.09 -> 0.86 between L15 and L16; last-row cos_U tracks the dip (finding 3); S24 says the causal effect moves to the last token only at L17.
- Against: the mechanism is not testable from the tables in hand; per-row medians that the README mentions are absent from the gain_probe CSVs.
- Discriminator: the row-weighted (attention or gradient) gamma at L15 and per-pair bimodality, both from P30 per_pair.parquet.

Other, weaker candidates: superposition / feature absorption (atom_excess falls to 0.08 at L15 for OT, but recovers to 0.14 at L17 while capture goes 0.39 -> 0.84, so it does not track capture after L17; Spearman 0.33, n = 8). The discriminator would be feature-level: whether the top atom of the DAS direction is split across several latents at L15.

## Inconsistencies / red flags

- **"gamma_U ~1 for OT" is a context-row number.** Group all is 89 % ctx rows. The last-row group gives gamma_U 0.31 at L15. The G10 table and the S43 OT exception should be read with that in mind.
- **capture_last and capture_ctx are not interpretable at L3-18.** full_last ~0 (|x| <= 0.02) makes the ratios explode (-9.29 PC L18 ctx, -3.74 OT L18 ctx; 1.84 PC L3 last). Only capture_all is usable at mid-depth.
- **Pooled gamma vs per-pair median.** OT L15: gamma_whole 0.999 vs median pair ratio 0.33. The two statistics answer different questions; the paper should not call the along-U gain "not attenuated" without the per-pair number next to it.
- **rlin is not a matched null** (CE +1.4-1.5 nats). The "information in x" claim therefore rests on lin vs linxh / clin (same information, same negative answer) rather than lin vs rlin.
- **OT L15 capture differs across sources.** S16 says 0.43; G1 mean over seeds 0.37; G10 (P50) 0.39. Same dictionary name (L15_gs2_1b_all_L15_16k_small). Probably different runs or seed sets; not resolved (not recomputed).
- **Lin overshoots gamma (1.18) yet capture rises.** The gamma and capture metrics do not agree in sign of the correction; the gamma-capture link is only approximate.
- **zlin = lin** (S42) and **slin not run**: the discriminating rung for H1 is missing from every ladder table.
- **Ctx-row caveat on Gemma 2 too.** Gamma statistics on Gemma 2 (P42, P51) use group all, which is ctx-dominated by construction. The ctx/last energy split was checked for Gemma 3 OT only; for Gemma 2 it is not checked.
- **Model labels.** P52 is Gemma 3 1B with the big (higher-L0) dictionary (names gs2_1b_all_*_16k_big), not Gemma 2. Gemma 2 ladder tables are P51 (16k) and P54 (65k).

## What would strengthen or overturn the paper's claims

- Strengthen: a row-weighted or per-pair gamma that tracks capture on OT as it does on PC / IOI. A bimodal per-pair effect distribution at L15 would support a switch mechanism, not attenuation.
- Overturn H1-as-the-story: slin matching lin's repair closes the gap in-span (supports H1); slin not repairing while lin does would argue that the repair is a linear skip of x outside the codes, which is not a dictionary property.
- Overturn the "information in x" claim: a fidelity-matched null (a random linear map of x fitted to the same generic-text error variance, or a ridge on x with the codes replaced by a random dictionary) that repairs as well as lin.
- Overturn H2 for OT: oracle per-pair scaling that does not recover OT capture.

## Suggested experiments (max 5)

1. **Row- and pair-weighted gamma on OT (P30, L13-17).** Weight rows by the final-token attention to the row (or by the NLDR gradient) and recompute gamma_U per pair. Expected if H3 / a1: weighted gamma ~0.4 at L15, ~1 at L16; if H2: stays ~1, so the dip is not a linear slope at all.
2. **slin rung (sub-threshold positive pre-activations, ridge, generic text), Gemma 3 L13-17 OT / PC / IOI.** Expected if H1: repairs like lin (~+0.3 to +0.4); if not: the lost information is out of span and the repair is a linear skip.
3. **Fidelity-matched null for lin.** Random linear map of x with matched FVU/CE (not matched norm; rlin destroys CE). Expected if the information claim holds: no repair. Also add a ridge on x with the thresholds set so that the reconstruction is unchanged.
4. **Per-pair effect-ratio distribution at L15 vs L16 (OT), from P30/per_pair.parquet.** Expected if H3 / a3: bimodal; if a continuous shift: a smooth attenuation.
5. **Oracle per-pair along-U scaling (true gain per pair) on PC, IOI, OT at L11-17.** Expected if H2 is task-specific: recovers PC / IOI, not OT.
