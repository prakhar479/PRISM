# PI, round 3 (final): claim register, outcome-dependent framing, last analyses on existing data

Inputs: all r1/r2 notes, docs/NEXT_BATCH7_PLAN.md (arms iso/isot, mslin, nrslin/fslin, full_along_U_s<p>; rules 1-3), my
r2_unified.csv. One new computation: TEAM/work/pi/r3_sstar_das8.py → r3_sstar_das8.csv (T19 redone with rank-8 DAS only, see 3.E1).
Scope for every claim: Gemma Scope (Gemma 2 2B) and Gemma Scope 2 (Gemma 3 1B) JumpReLU residual SAEs only, rank-8 DAS
(rank-1 DAS agrees; difference of means is invalid), tasks PC/OT/IOI (+ add_chain on Gemma 2, refusal descriptive).

## 1. Final claim register (status, exact wording)

### SOLID
- **R1 Atlas.** *"Causal capture of a rank-8 DAS subspace through the SAE reconstruction depends on depth and model. On Gemma 3 1B,
  people-cities and object tracking fall from ≥ 0.9 (L0-7) to 0.37-0.49 at L15 with the sparser dictionary (0.49-0.61 with a 6×
  denser one). IOI shows isolated drops at L13 and L17 with the sparser dictionary only. On Gemma 2 2B capture declines gradually
  with depth to 0.58-0.75."*
  - Dip contrast 0.27 [0.09, 0.37] (task cluster).
  - The DAS subspace mediates 0.5-0.7 of the clean A/B effect; the mediated share is reported next to every capture.
- **R2 Behaviour.** *"In behaviour the loss is larger: at Gemma 3 L15 the features-only write-back flips 2 % (people-cities) and
  13 % (object tracking) as many pairs as the true write-back."* The depth minimum is the same under NLDR, prob and flip.
- **R3 Fidelity is not a locator.** *"No label-free statistic we measured (FVU, CE increase, relative error, L0, generic difference
  gain, switch counts, linear predictability of the error) adds out-of-block predictive value for capture over a smooth depth
  trend. Within a layer, fidelity does order dictionaries."*
- **R4 The ladder, as a contrast** (skeptic's identity stated first).
  - *"A ridge from the token's residual x to the SAE error, fitted on generic text without labels, rebuilds the reconstruction as
    x + [x̂ − L(x)] (L = the task-blind linear predictor of x̂). By construction it re-inserts part of x. It raises capture by
    +0.29 [0.25, 0.33] (54 cells, range 0.05-0.52), to a ceiling near 1."*
  - *"Across cells this gain is about half a generic un-shrink that tracks the FVU it removes, and half a deficit-specific part
    (d_lin ≈ 0.77·ΔFVU + 0.50·deficit)."*
  - *"The same ridge on the active codes or on the reconstruction LOWERS capture (−0.07 [−0.09, −0.04]; −0.05 [−0.07, −0.03]).
    A random map of equal norm leaves it unchanged (0.000 [−0.003, 0.003]). The map applied to another row's difference adds
    ≤ 4 % of lin."*
  - *"So the shortfall is information the encoder discards, not a decoding error."*
- **R5 Pair-specific.** *"The repair restores the pattern of effects across pairs, not only their mean. Its correlation with the
  true write-back rises in 15/15 cells, which no common gain can do. The random-map and wrong-row controls do not raise it."*
- **R6 Rank law.** *"A rank-k truncation of the repair recovers ≈ (1-2)·k/d of its gain; k ≤ 64 recovers < 15 %. No
  low-dimensional subspace of the error carries the causal shortfall, and label-free k ≤ 32 subspaces are equivalent to random."*
- **R7 Negatives.** *"Gains fitted on text (scalar, per-axis, matrix) lower capture slightly (−0.015 to −0.06), as expected if
  x̂ ≈ E[x | codes]. KL fine-tuning moves capture by no more than the replicate floor (+0.02-0.05, one cell +0.22). Our
  difference-aware loss makes dictionaries worse."*
- **R8 Readout linearity** (appendix). *"The model's response is close to linear in the size of the patched U-component, so
  rescaling the dictionary's component by s* ≈ 1/capture restores the mean effect."*
  - Rank-8 numbers: median s*·capture 0.998 (Gemma 3) and 1.015 (Gemma 2); r(s*, 1/capture) 0.98 / 0.93; s* up to 2.6-2.7 at
    L15.
  - Stated as a calibration of the readout, never as evidence of direction.

### QUALIFIED (wording depends on the box)
- **Q1 Mean attenuation plus pair-specific distortion** (rule 3 decides).
  - Default wording: *"Along the causal subspace the dictionary mainly attenuates the variable: a scalar restores the mean.
    On Gemma 2 a scalar also restores most of the pair-by-pair pattern. At the Gemma 3 dip it does not: after the best rescaling,
    1 − corr² = 0.16 remains (0.03 on Gemma 2), and output-space R² is 0.82-0.87 versus 0.96-0.99 elsewhere."*
  - At the answer token, cos_U is 0.47-0.65 at the dip.
- **Q2 The sub-threshold carrier** (rule 2 decides).
  - Default wording: *"At the Gemma 3 dip layers (L13, L15), a task-blind ridge on only the positive sub-threshold
    pre-activations reproduces the true write-back pair by pair better than the full ridge on x (6/6 cells) and better than any
    rescaling (5/6). At L17 and on Gemma 2 it repairs part of the loss (capture 0.81-0.98), and the full ridge carries an
    additional component."*
- **Q3 Model contrast.**
  - *"The two patterns (mid-depth dip vs gradual decline) belong to two model × dictionary-family combinations. Model, dictionary
    recipe and L0 (≈ 20 vs ≈ 75) are confounded."*
  - Denser dictionaries raise capture (+0.09 Gemma 3, +0.03 Gemma 2).
- **Q4 Magnitude dependence.** *"Small differences are attenuated more (answer-token vs context rows, rho 0.81-0.84; tertiles in
  OT and IOI). It is flat in people-cities."* Stated as consistent with a threshold, confounded with row type.
- **Q5 Theory** (explanatory section).
  - The JumpReLU expected-gain law g = Φ(u) + τφ(u), and a toy that reproduces R4, R6 and R7 from regression dilution of a
    thresholded code.
  - Limits: it cannot rank cells, and the threshold factor alone does not track depth.

### DROPPED
- "s* = 1/capture shows pure attenuation" / "aligned but shrunken copy" / "cos_U 0.85-1.0" (span-pooled).
- "Information is in x" as a discovery (true by construction).
- "plin = lin's map on another token's x". It is lin's map applied to another row's difference (torch.roll 37).
- "Dip in all three tasks"; "Gemma 2 has no dip"; "21-35× seed sd".
- "Gain proportional to deficit" (use: a ceiling near 1).
- "slin ≈ lin on Gemma 2" (my r1 F4).
- The L0^−0.3 law.
- T19 as published (das1 mixed into s100).
- Any claim beyond Gemma Scope / Gemma Scope 2 JumpReLU.
- Any label-free locator, unless box CPU job threshold_stats passes my r2 rule 4.

## 2. Title / abstract / contributions under the three outcomes
The outcomes act on different claims and can combine: (b) acts on Q2, (c) acts on R4/R6. Precedence: write (c)'s ladder text
whenever rule 1 fails, and (b)'s carrier text whenever rule 2 fails.

**Outcome (a): controls favour us** (rule 1: d_lin − d_iso ≥ 0.15, CI > 0, rising with deficit; rule 2: slin ≥ 2 × mslin and
near ≥ 1.5 × far).
- Title: *What the Threshold Throws Away: Sparse Autoencoders Lose Causal Variables Below the JumpReLU Threshold.*
- Abstract (5 sentences):
  1. We measure how much of a task's causal variable (a DAS subspace) survives when a model runs on its SAE reconstruction,
     layer by layer, on Gemma 2 2B and Gemma 3 1B.
  2. Capture falls to 0.37-0.49 at mid depth on Gemma 3 (the features-only write-back flips 2-13 % as many pairs as the true
     variable), and no standard fidelity metric locates where.
  3. The shortfall is information the encoder discards. A label-free linear readout restores it beyond a matched isotropic
     un-shrink, while maps of the active codes or the reconstruction make it worse. The gain is pair-specific and spread across
     dimensions (rank k recovers ≈ k/d).
  4. At the dip it is carried by positive pre-activations just below the per-feature thresholds: a readout of that band beats
     the mirror band below zero and the far half of the band, and reproduces the true intervention pair by pair better than any
     rescaling.
  5. Gains, label-free subspaces and cheap fine-tuning do not fix it. We give a threshold-gain theory and a reporting standard.
- Contributions: (i) the capture atlas + behavioural loss; (ii) fidelity ≠ locator (out-of-block); (iii) the controlled ladder
  with the identity stated; (iv) the dead-zone attribution with matched controls; (v) theory + checklist.

**Outcome (b): mirror ≈ slin** (mslin ≥ 0.5 × slin, or near ≈ far).
- Title: *Fidelity Is Not Faithfulness: Sparse Autoencoders Discard Causal Information the Encoder Still Sees.*
- Sentences 1-3 and 5 as in (a). Sentence 4 becomes:
  *"The lost information is readable from the encoder's own pre-activations, but not specifically from the band the threshold
  zeroes. Readouts of the negative band do as well, so it is a property of the encoder's dense projection, not of thresholding."*
- Q2 is moved to "dropped / negative". The theory section keeps the dilution account and loses the dead-zone emphasis.
- Contribution (iv) becomes "where the information is not: active codes, reconstruction, low-rank subspaces".

**Outcome (c): iso ≥ lin** (d_iso ≥ 0.8 × d_lin).
- Title: *Sparse Autoencoders Shrink the Causal Variables They Keep: A Layer-wise Causal Audit of Gemma Scope.*
- Sentence 3 becomes:
  *"On task differences the dictionary acts as a near-isotropic shrinker: re-inserting a fixed fraction of x (one scalar,
  label-free) restores capture as well as a full linear map. This explains why the repair is spread over dimensions (rank k
  recovers ≈ k/d) and why no map of the codes helps."*
- Sentence 4: keep only if rule 2 passes, phrased "the shrinkage is concentrated in the sub-threshold band". Otherwise use (b)'s
  version.
- R4's "deficit-specific part" and R5 are kept only if iso fails to raise per-pair correlation as lin does. Report Δcorr for iso
  (a scalar on x, unlike a gain on x̂, can add pair-specific content).
- Contribution (iii) becomes "a one-parameter account of what the dictionary loses, and why gains on x̂ cannot fix it".

**Rule 3** (true scaled write-back) modifies all three only in Q1:
- if features-only(p = 1) is matched per pair by true(p = capture), i.e. NRMSE(feat vs true(κ)) at the dip ≤ 1.5 × the
  clean-layer value: write *"attenuation; the per-pair residual is readout nonlinearity"*;
- otherwise write *"mean attenuation plus a 13-18 % pair-specific residual"* (the plan's wording, which I adopt).

## 3. Minimal extra analysis on EXISTING data, before the box returns
- **E1 (done).** T19 regenerated with rank-8 DAS only (r3_sstar_das8.csv).
  - s* by interpolation on the grid: Gemma 3 1.16-2.69, Gemma 2 1.12-1.73.
  - Median s*·cap 0.998 / 1.015, range 0.93-1.16; r(s*, 1/cap) 0.98 / 0.93.
  - Replace T19 and the R8 numbers with these (old: 2.5 at the dip, r 0.95/0.94).
- **E2 (statistician, ~1 h CPU).** Freeze the per-pair readout for the box now: NRMSE vs the true write-back and Δcorr, as in
  r2_unified.py.
  - Run it with a hierarchical bootstrap (pairs within seed within cell; layer clusters) on P62/P63, so the box's arms drop into
    the same script.
  - With 3 Gemma 3 layers the cluster CI is descriptive; say so.
- **E3 (causal, done in their r1).** Add the mediated-share column (feat/span) and flip/prob capture to T01, as the plan's wording
  constraints require.
- **E4 (me / skeptic, ~1 h).** Write the rule-3 comparison script against P60 (feature curve), so only the new
  `full_along_U_s<p>` rows are missing.
  - Interpolate each pair's true curve at p = capture and compute NRMSE(feat vs true(κ)) per cell.
  - Fix the clean-layer reference as Gemma 3 L9/L22 and Gemma 2 L6/L24 before the data arrive.
- **E5 (writer).** Draft the three abstracts above as interchangeable blocks.
  - Fix T18 column names (`base` → `dict`; `clo_*` = gap closure, separate from capture deltas).
  - Correct the plin sentence everywhere.
- Nothing else. Every other open question (second dictionary family, magnitude titration, downstream demo, larger model) is
  named as a limitation or future work, not analysed further on the current data.
