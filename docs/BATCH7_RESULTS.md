# Batch 7 (controls box, run-b7-2): results, verdicts, and what the paper can now claim

Data: results branch `results/b2-x10-server-run-b7-2` (P64 / P65 ladder + controls; P66 / P67 titration on every atlas layer). Rank-8 DAS, 3 seeds, pairs with `f_pilot`. Tables in `analysis/batch7/`
(arms_cells.csv, titration_cells.csv, titration_le2_cells.csv, contrasts.json, verdicts.txt, ts_log.txt). Scripts: `scripts/analyze_batch7.py`, `scripts/analyze_titration.py`, `analysis/batch7/*.py`.
The first attempt of this box (run-b7-1) died on two bugs of ours (hslin/h2slin fell into the MLP path; threshold_stats asked for CUDA); fixed in e64d1eef. TS_P66/TS_P67 (clean-layer threshold statistics) failed again: those base-only cells never cached generic residuals; queue `pilot-x11-server` (P68/P69) fixes that.
Team round 4: only the mechanism note landed (`paper_artifacts/team/r4`); the other five analysts were stopped and the remaining analyses were done by the main session.

## 1. Mean capture (cells: Gemma 3 L13/15/17 x PC/OT/IOI = 9; Gemma 2 L12/18 x add_chain/OT/PC = 6)
| | base | lin | iso (scalar ridge) | isot (tr W_lin / d) | slin | mslin (mirror) | near | far | hslin (random half) | h2slin |
|---|---|---|---|---|---|---|---|---|---|---|
| Gemma 3 | .550 | .935 | .737 | .963 | .903 | .858 | .732 | .850 | .828 | .835 |
| Gemma 2 | .767 | 1.061 | .978 | 1.107 | .925 | .920 | .857 | .881 | .872 | .870 |
Per-pair correlation with the true write-back .95-.99 for every arm (base .87 / .96).
Flip capture at the natural step (`analysis/batch7/arms_flips.csv`; share of pairs flipped to the A answer relative to the true write-back): Gemma 3 base .39, lin .87, iso .62, isot .93, slin .85, mslin .79, near .64, far .78, random half .77 / .76; Gemma 2 base .58, lin 1.07, iso .93, isot 1.13, slin .85, mslin .85, near .72, far .77, random half .75 / .76. The behavioural reading is the same as the logit one (PC L15 Gemma 3: base .02, lin .59, isot .71).

## 2. Pre-registered rules (docs/NEXT_BATCH7_PLAN.md), as written
| rule | Gemma 3 | Gemma 2 | verdict |
|---|---|---|---|
| C1 lin - iso >= .15, CI > 0 | +.198 [.140, .273]; iso/lin .49 | +.094 [.001, .170]; iso/lin .68 | PASS g3, FAIL g2 |
| C2a slin >= 2 x mslin | slin - 2 mslin -.264; slin/mslin 1.14 | -.148; 1.03 | FAIL |
| C2b near >= 1.5 far | -.268; near/far .61 | -.078; .80 | FAIL |
| C3 true write-back at p = capture minus capture | -.023 [-.073, +.038] | +.003 [-.030, +.032] | g3: keep "pair-specific residual" wording; g2: pure attenuation allowed |
| 4 titration, rise cap(4) - cap(.25) >= .2 in >= 5/6 dip cells AND flat at clean layers | 9/9 dip cells >= .2 (mean .54) but clean layers NOT flat (L22 .44-1.05, L9 .05-.25); Gemma 2 rises everywhere | | half passed: see caveat below |
Under the plan's own mapping this is outcome (b) (mirror ~ slin: retract the sub-threshold-carrier claim) and, for the isotropic comparator, outcome (c) (see 3).

## 3. Caveats that change how the verdicts must be read
1. **The isotropic comparator.** capture(iso) = capture(base) + alpha exactly, because the along-U patch of an `x_hat + alpha (x - m)` dictionary adds alpha x the true write-back. C1 therefore only compares lin's along-U gain with a scalar. The pre-registered scalar (ridge alpha ~ .19) is weak; the sensitivity arm `isot` (alpha = tr(W_lin)/d ~ .41, label-free) recovers MORE than lin (g3 .963 vs .935; g2 1.107 vs 1.061; mechanism note: lin - isot = -.03 / -.05). So on this box lin carries nothing beyond a scalar isotropic re-insertion at lin's mean gain, the earlier "deficit-specific half" of lin does not survive against isot, and the isotropic account (outcome c) is the fair reading. isot overshoots on Gemma 2 (+.11).
2. **C2 does not locate the repair.** Every band (positive sub-threshold, mirror, near, far, a random half of the latents) recovers 70-100 % of lin on Gemma 3; a ridge on ~700-1400 entries of the encoder pre-activations spans the space of x. near/far were never density-matched (far holds ~7x more entries; per entry near is ~5x more effective at all five dictionaries, mechanism note) and the mirror-band density was not logged. So C2 shows that band-specificity was NOT established, not that the dead zone is irrelevant.
3. **Titration p >= 4 is off-distribution.** The model's own response to the TRUE write-back is monotone only up to p ~ 2 (true/full_A at L15 PC: .11, .27, .57, .77 at p = .25, .5, 1, 2, then .67, .57, .57 at 4, 8, 10; at L17 / L22 it explodes to 3-6x). Ratios there are meaningless (capture up to 2.9). The pre-registered rule 4 was set before this was known (the theorist had warned about readout concavity). Verdict as registered: dip half passes, flat-at-clean-layers half fails. The analysis below restricted to p <= 2 is POST HOC.

## 4. Titration, p in {.25, .5, 1, 2} (post hoc; `analysis/batch7/titration_le2.py`; pair bootstrap per cell, layer-cluster CI per model)
| | cap(.25) | cap(.5) | cap(1) | cap(2) | rise (2 vs .25) | flip capture at p = 1 | at p = 2 |
|---|---|---|---|---|---|---|---|
| Gemma 3 (6 layers) | .527 [.459,.620] | .550 | .626 [.541,.721] | .859 [.814,.904] | +.332 [.210,.428] | .508 [.392,.638] | 1.024 [.953,1.088] |
| Gemma 2 (4 layers) | .632 [.577,.687] | .680 | .795 [.755,.846] | .898 [.797,.995] | +.266 [.095,.387] | .646 [.543,.782] | 1.034 [.964,1.082] |
- A linear shrinkage predicts a flat curve; the data rise steeply. At twice the natural step the features-only write-back recovers ~86-90 % of the logit effect and ~100 % of the flips; at the natural step only ~51-65 % of the flips (flip capture at p <= .5 is undefined where the true write-back flips nothing; not reported).
- The rise is the SAME at dip and clean Gemma 3 layers (rise .391 at L13/15/17 vs .387 at L9/L11); the dip layers sit lower (cap(1) .55 vs .65, cap(2) .85 vs .91). Late layers (Gemma 3 L22, Gemma 2 L24) have rise <= 0 within p <= 2: their true response saturates.
- Reading: the loss is step-size dependent at EVERY layer; the atlas dip is a shift of that curve, not a separate phenomenon. Consistent with a threshold (jump) code; a compressive readout would give the same shape, so this does not isolate the dead zone.

## 5. Claim register v2
**Solid.** (R1) atlas of capture by depth/model/task (Gemma 3 L15: .37-.49; Gemma 2 gradual to .58-.75) and the larger behavioural loss; (R3) fidelity metrics do not locate it; (N1) step-size dependence, with flips fully restored at 2x (section 4); (N2) a task-blind linear readout of the encoder INPUT restores capture while readouts of the codes or the reconstruction do not (earlier box), and the repair is isotropic: a single scalar re-insertion at lin's mean gain does as well as lin (isot >= lin); rank law ~(k/d)^p; (N3) the repair is not specific to any band of the pre-activations (any ~700 entries do).
**Qualified.** threshold / jump account as the explanation of N1 (alternatives: any compressive nonlinearity; p >= 4 uninterpretable); alpha_isot = tr(W_lin)/d as a label-free layer-level estimate of the shortfall (3 g3 layers: alpha .47/.45/.32 vs mean deficit .51/.48/.36, corr .85 over 9 cells but mostly layer; overshoots on g2) -- to be tested on all 26 + 12 layers by P68/P69 before it is claimed; sub_ratio / l0 as the dictionary-level difference between Gemma 3 and Gemma 2 (5 dictionaries; descriptive).
**Dropped.** "lin carries a deficit-specific, sub-threshold part" (C1 vs isot, C2); "sub-threshold carrier" as a specific claim; "dead-zone titration signature" as pre-registered (p = 4 off-distribution); sub-threshold-specific wording anywhere.

## 6. Thesis the data support, and what is still needed
Thesis: **SAE reconstructions attenuate small causal steps, in a step-size-dependent but spatially isotropic way; the lost signal is recoverable from the encoder input by a scalar re-insertion, not from the sparse code.** Candidate title: "Sparse Autoencoders Shrink Small Causal Steps".
Remaining (cheap): (1) run `pilot-x11-server` (stage 1 of 38 layers + CPU `threshold_stats` with alpha_iso / alpha_isot / mirror density): turns the 5-point descriptive Gemma 3 vs Gemma 2 pattern into 38 layers and tests alpha_isot as a label-free locator; (2) [done: flip capture of isot .93 vs lin .87 on Gemma 3] ; (3) figures: capture(p) curves per layer, arms bar chart with the identity annotated. If (1) fails the paper is a careful measurement + negative-results paper; if it succeeds it also contains a label-free locator.


## Addendum (2026-12-12): P68/P69 scale statistics and the label-free locator

Queue pilot-x11 ran on run-b7-3 (no Gaussianity fields). The publish step collected 0 runs (TS runs live in runs/TS and P68/P69 are stage-1 only, no manifest); the CSVs were exported by hand (branch results/x11-ts-csv; copies in analysis/batch7/ts11/). Script: analysis/batch7/locator.py.
- alpha_isot vs the task-mean deficit per layer: Gemma 3 (26 layers) raw Spearman 0.66 (circular-shift p 0.038), detrended 0.36 (p 0.85); Gemma 2 (12 layers) 0.26 / -0.06. Fit on one model and applied to the other: rho 0.26 (g3->g2), 0.66 (g2->g3); rmse 0.09-0.12 on deficits of mean 0.19-0.22.
- Best statistic: theta/sigma on Gemma 3 (raw 0.87, p 0.038; detrended 0.75, p 0.077); on Gemma 2 raw 0.75 (p 0.083), detrended 0.17. 18 tests, post hoc.
- Verdict: the alpha_isot locator is NOT supported; no dictionary statistic locates the deficit once depth is removed. Claim register: "fidelity-not-locator" extended to dictionary-scale statistics; "alpha_isot locator" dropped; theta/sigma is a hypothesis only.
