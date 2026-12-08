# PI — round 1 (big picture, three deep questions, a unifying account, what is missing)

Read: THE_STORY, CONSOLIDATED_FINDINGS, CLAIMS_LEDGER, CATALOGUE A8, tables T01/T03/T06/T18/T19/T21/T22, PF fidelity, harness
`conditions/__init__.py` (definitions of feat_A_along_U, scaled conditions). New analyses are per pair from P60-P63 parquet.
Scripts and outputs: TEAM/work/pi/ (`pp_lib.py`, `q1_scaling.py`→`q1_scaling.csv`, `q1b_shape.py`→`q1b_shape.csv`,
`q1c_perseed.py`→`q1c_perseed.csv`, `q2_ladder_pp.py`→`q2_ladder_pp.csv`, `q3_laws.py`→`q3_shape_deficit.csv`).
Per-pair effect e = D(cond) − D(clean_B), D = logit_A − logit_B, f_pilot pairs, DAS rank 8 (3 seeds), same as `capture_table`
(capture = mean e_feat / mean e_full; my cell captures reproduce T19 `s100` to 3 decimals).

## (a) The contribution, in five sentences (what an area chair should remember)
1. The causal task variable that sparse autoencoders lose does not go missing because a feature is absent. JumpReLU thresholds zero out
   a distributed set of positive pre-activations that sit below threshold, and that is where the variable goes: a label-free ridge
   fitted on generic text that reads only those values restores capture from 0.37–0.54 to 0.81–0.92 at the Gemma 3 mid-depth dip.
   The same kind of map does nothing when it reads the active codes, the reconstruction, another token's x, or a random matrix.
2. The loss is invisible to the usual fidelity metrics and depends on depth. It is a mid-depth dip on Gemma 3 1B (Gemma Scope 2, L0≈20)
   and a late, task-dependent decline on Gemma 2 2B (Gemma Scope, L0≈75–85).
3. NEW (this round): on Gemma 3 the loss is information, not only gain. Per pair, the sub-threshold repair brings the pattern of effects
   back to corr 0.93–0.99 with the true write-back. The best oracle rescaling of the dictionary's own U-component cannot do that
   (Δcorr slin − best scale > 0 in 27/27 seed×cell, median +0.049). On Gemma 2 the same rescaling already does it: there the loss
   really is attenuation.
4. The recoverable part is high-rank (rank 256 of lin gets 10–35 %), so there is no "dark-matter direction". Capture also behaves like
   a transmission coefficient with a measurable nonlinear readout. The headline "s* = 1/capture" mostly re-expresses that the response
   is close to linear in the injected vector. It is not independent evidence for geometry (see F1).
5. Take-away for practitioners: at the depths where models compute task variables, the threshold rule discards weak evidence that the
   model still reads. Faithfulness has to be measured causally, and the encoder's dead zone (not the dictionary's directions) is what to
   fix.

## (1) Findings (numbered; n, CI, source)
F1. **"s* = 1/capture" is close to a tautology of linear response, and the response is not linear in the way the claim assumes.**
   The scaled condition is x̂_B + s·P_U(x̂_A − x̂_B) + ε_B (harness conditions L302–303). If the logit response is linear in the injected
   vector, capture(s) = s·capture exactly, so s* = 1/capture holds whatever the geometry: the test checks linearity, not alignment.
   Measured linearity ratio cap(1.5)/(1.5·cap) (`q1_scaling.csv`, `lin_s150`):
   - Gemma 3 cells with cap < 0.55: 1.06–1.18, i.e. **superlinear** (n = 7; one cell 0.98).
   - cap ≥ 0.75: 0.92–1.02.
   - Gemma 2 add_chain: 0.71–0.90 (saturating).
   - Pooled Spearman(cap, lin_s150) = −0.66 [−0.85, −0.34] (cell bootstrap, n = 30).
   Consequence: s*·cap ranges 0.88–1.22 (T19; median 0.98 Gemma 3, 1.01 Gemma 2). At the dip, capture slightly *understates* the
   geometric transmitted fraction 1/s* (OT L15: cap 0.365, 1/s* 0.394).
   **S56 / C17 should be reworded:** "the response is near-linear in the injected U-component, so a scalar oracle restores the *mean*".
   The geometric statement (aligned, short) must rest on cos_U / length_U (T21), not on s*.
F2. **Per pair, the oracle rescaling does NOT restore the Gemma 3 dip; the sub-threshold repair does.**
   - Pure attenuation (v_feat = k·v_full per pair) predicts that the write-back at s = 1/k reproduces the full write-back pair by pair,
     whatever the downstream nonlinearity.
   - Gemma 3 dip cells, corr(e_s, e_full) rises with s but plateaus (`q1b_shape.csv`): OT L15 0.80 → 0.92; IOI L13 0.74 → 0.85;
     PC L15 0.76 → 0.92.
   - slin at the same cells reaches 0.978 / 0.970 / 0.980, and lin 0.959 / 0.944 / 0.963 (`q2_ladder_pp.csv`).
   - Per seed, with a pair bootstrap of corr_slin − corr_best-scale (`q1c_perseed.csv`):
     - Gemma 3: 27/27 seed×cell have CI > 0, median +0.049, range +0.006 (OT L17) to +0.132 (IOI L13).
     - Gemma 2: 10/18 > 0, median +0.003, i.e. scale ≈ slin.
   - Shape deficit 1 − corr² (`q3_shape_deficit.csv`): the best scalar removes 35 % of it on Gemma 3 (mean of 9 cells) and 58 % on
     Gemma 2 (6 cells); slin removes 75 % / 69 %.
     Residual after the best scale: 0.16 (Gemma 3) vs 0.034 (Gemma 2). Residual after slin: 0.057 / 0.024.
   - Reproducibility ceiling: the same cell run twice (P60 vs P62 base) gives per-pair corr 0.995–1.000. These are not noise.
   - Caveat: the s grid is coarse (1, 1.25, 1.5, 2, 3). The corr curves are flat near their maximum, so a finer grid could add little.
F3. **Repairs add pair-specific information, controls do not.** Corr across pairs is invariant to any common gain.
   - Δcorr(lin − base): CI > 0 in all 15 P62/P63 cells; Gemma 3 +0.04 to +0.21, Gemma 2 +0.008 to +0.10.
   - Δcorr(slin − base): CI > 0 in 15/15.
   - plin: |Δcorr| ≤ 0.013 in 13/15; −0.014 / −0.024 at Gemma 2 add_chain.
   - rlin: ≤ 0.02 in magnitude, mostly ≤ 0 (`q2_ladder_pp.csv`).
   - Rank-256 lin gets roughly a third of lin's Δcorr.
   This is a gain-free version of the ladder: it hardens C7 against the objection "lin just raises the gain".
F4. **On Gemma 2, slin ≈ lin in faithfulness; lin's extra capture is overshoot.**
   - Capture after repair (6 cells): slin 0.87–0.98, lin 0.99–1.23 (overshoot above 1 in 4 of 6).
   - Mean |1 − cap|: slin 0.076, lin 0.063. Mean per-pair corr: slin 0.988, lin 0.990.
   - The ledger's qualifier "slin recovers half to two-thirds of lin on Gemma 2" compares against an overshooting reference. Restate
     C18 as "slin restores capture to 0.87–0.98 and per-pair corr 0.99, matching lin" (`q2_ladder_pp.csv`).
F5. **Residual-deficit law.** Fit through the origin: 1 − cap_after = ρ(1 − cap_before) (`q3_laws.py`, cell bootstrap).
   - slin: ρ = 0.22 [0.14, 0.29] on Gemma 3 (n = 9), 0.34 [0.28, 0.38] on Gemma 2 (n = 6).
   - linr256: ρ = 0.70 [0.59, 0.77] / 0.82 [0.75, 0.87].
   - lin on Gemma 2: ρ < 0 (overshoot).
   So the dead-zone ridge removes a near-constant ~70–80 % of the deficit, whatever its size. That is a candidate law; the cells are few.
F6. **Magnitude dependence of the per-pair shrink (weak, task-specific).** Ratio of mean effects by tertile of the clean difference eA
   (an independent variable, so no regression to the mean) (`q1_scaling.csv`, `ratioA_t*`):
   - Rises with magnitude for OT (L13 0.40 / 0.53 / 0.57; L15 0.29 / 0.35 / 0.41) and IOI L13 (0.43 / 0.45 / 0.50).
   - Flat for PC (L15 0.374 / 0.376 / 0.376).
   A soft-threshold signature (small differences lost more) for two of three tasks only. Descriptive; no CI computed yet.
F7. **Model contrast in the dictionaries themselves** (PF fidelity, all PF runs):
   - Gemma Scope 2 (Gemma 3) "small": L0 14–25 per token. Gemma Scope (Gemma 2) canonical: L0 59–85 (143–171 at L2) at similar or
     higher FVU (0.13–0.23 vs 0.15–0.25).
   - Switch decomposition (T06 / T06b): n_switch per row 5–7 (Gemma 3) vs 13–38 (Gemma 2). gamma_both ≤ 0.12 in both models, so the
     linear "co-active" pathway carries almost nothing; small differences cross the dictionary through switches.
   Hypothesis (not tested): a coarser "quantizer" (fewer active and switching latents) is what makes Gemma 3 lose pair-specific
   information while Gemma 2 only attenuates. Confound: model and dictionary family are not crossed.
F8. A tried and failed diagnostic: a label-free CE gain from slin/lin as a predictor of the capture deficit. Only 5 distinct layer×dict
   points in T22 (Spearman 0.7–0.9, meaningless at n = 5). Not usable.

## (2) A unifying quantitative account (proposed; partly tested above)
**Model "transmission + dead-zone information".** For a minimal pair, let v = P_U(x_A − x_B) be the causal difference and
v̂ = P_U(x̂_A − x̂_B) its reconstruction. Write v̂ = κ·v + η, where κ is a cell-level transmission coefficient and η is
pair-specific distortion orthogonal in effect to v. The logit response is e = f(v), smooth and slightly convex near small pushes
(F1). Then:
- (P1) capture = f(κv + η)/f(v) ≈ κ·(1 + curvature term). Predicts s*·cap = 1 + O(curvature), with the sign set by convexity.
  **Observed** 0.88–1.22, correlated with lin_s150. Supported.
- (P2) The best scalar fixes κ, not η. Predicts that the per-pair corr after the best scale is below 1 by an amount set by ‖η‖.
  **Observed** a residual 1 − corr² of 0.16 on Gemma 3 and 0.03 on Gemma 2. Supported. η is large only on Gemma 3 at mid depth.
- (P3) Both κ < 1 and η come from the JumpReLU dead zone. For latent i with pre-activation density p_i, a small shift δ has expected
  output gain g_i = P(z_i > θ_i) + θ_i p_i(θ_i): the first term is the co-active part, the second the switching part. A ReLU would
  give P(z_i > 0).
  - Expected attenuation per latent: Δ_i = ∫_0^θ_i [p_i(z) − p_i(θ_i)] dz. It is positive whenever the density falls through the
    dead zone (typical for sparse codes).
  - η is the quantization noise of the few switching latents; its variance across pairs should fall roughly as 1/n_switch.
  - Predictions:
    - (i) slin removes both κ and η. **Observed**: ρ 0.2–0.3 and corr 0.93–0.99.
    - (ii) Dictionaries with more switches per difference (Gemma 2: 13–38 vs 5–7) have smaller η. **Observed** qualitatively,
      confounded with model.
    - (iii) Higher L0 within a model reduces both. Atlas: big L0 is +0.09 capture. The η part is untested: needs per-pair big-L0 data,
      which exist in P20 (miner).
    - (iv) TopK or BatchTopK dictionaries have a rank-dependent dead zone. The analogous "below-k" ridge should repair them, and a
      ridge on far-below-threshold (negative) pre-activations should NOT. Untested, and the key control (see (5)).
- (P4) The repair is high-rank because the dead zone is spread over thousands of latents, each contributing a tiny g_i deficit.
  Consistent with S55 and "~1000 oracle directions".
This turns three separately reported facts (attenuation along U, dead-zone repair, high rank) into one mechanism. The quantity to
measure is the per-latent density near threshold, which needs no labels.

## (3) Requests / challengeable hypotheses for round 2 (by role)
- **statistician**: (H-S1) recompute F2 with a hierarchical bootstrap (pairs within seed within cell) and a continuous s, interpolating
  each pair's e(s) on the 5-point grid. Claim to break: "slin beats any scalar rescaling per pair on Gemma 3 (27/27), not on Gemma 2".
  (H-S2) Is ρ (F5) constant across cells? Test slope ≠ intercept models on T03 (58 cells, lin) plus T18. I predict a constant ρ for
  slin and an overshoot term for lin.
- **mechanism**: (H-M1) η (the pair-specific part) is concentrated in pairs whose answer-row difference is small (F6: OT, IOI) and
  absent in PC. Explain why PC shrinks uniformly. Is PC read from context rows (T21 row groups)? (H-M2) The superlinear response at
  the dip (F1) is a property of the downstream circuit (a threshold-like readout), not the dictionary. Check whether full_along_U
  scaled down would show the same convexity; we lack that condition, so say what the existing rows allow.
- **causal**: (H-C1) F2 uses corr with the DAS full write-back as ground truth. Is DAS's U the right reference per pair? Compare the
  per-pair corr of the full write-back across DAS seeds (`corr_full_seed` in q1_scaling.csv: 0.58–0.97). Some per-pair variation is
  subspace-specific. Does that cap what any repair can reach? (H-C2) Should capture be redefined as 1/s* (the geometric transmission)
  rather than a ratio of means? It differs by up to 20 % at IOI L17.
- **miner**: (H-Mi1) Do P20 per-pair data (small vs big L0, every layer) show smaller per-pair distortion (higher corr at equal mean
  capture) for big L0? That is prediction P3(iii). (H-Mi2) Find any label-free per-layer statistic (gamma_switch, n_switch,
  switch_energy_share, gamma_nothr) that tracks the per-pair corr deficit, not only mean capture, across both models.
- **theorist**: (H-T1) Formalise P3 (expected JumpReLU gain g_i = P(z > θ) + θp(θ); attenuation = excess dead-zone mass over the
  threshold density). Derive whether it predicts superlinearity (F1) and a constant ρ (F5). (H-T2) Is "slin ≈ lin" trivial? With 16k
  latents, the positive sub-threshold set may span nearly all of R^d, so a ridge on z·1[0 < z ≤ θ] could just be "lin through a
  token-dependent mask". Bound how much of x a masked projection can carry.
- **skeptic**: attack C18 head on. The missing control is a ridge on the NEGATIVE pre-activations z·1[z ≤ 0] (equally x-derived,
  equally masked, not "the dead zone"), plus a random-latent-subset ridge matched in count. If either repairs like slin, the
  "sub-threshold" story reduces to "x is recoverable from many masked projections". Also attack F2: is the coarse s-grid hiding a
  better scalar?
- **literature**: verify and cite the JumpReLU SAE paper (thresholds, straight-through training), Engels et al. 2410.14670 (error
  predictable from x), and work on the SAE encoder amortisation gap or inference-time sparse coding. If someone has shown that encoders
  discard recoverable information, our dead-zone result must be placed against it. Also check TopK / BatchTopK and 2025–26 "dense
  latents" or "sub-threshold features" papers. Mark UNVERIFIED anything not fetched.
- **writer**: proposed reframe: title "The Threshold Forgets What the Model Still Reads", or keep "The Codes Forget What x Still Knows"
  with the subtitle "...causal information below JumpReLU thresholds is high-rank, pair-specific, and recoverable".
  - Lead figure: per pair, base vs best oracle scale vs slin against the full write-back, Gemma 3 L15 OT/PC and IOI L13, plus Gemma 2
    for contrast.
  - Demote "pure attenuation" to "attenuation of the mean".
- **applications**: what changes for someone doing circuit work with Gemma Scope 2 at layers 11–17? Propose a cheap, label-free
  layer-selection or "add slin" recipe and the evidence it would need. The per-nat CE efficiency of slin (T22: CE 0.228 → 0.122) is a
  selling point.

## (4) Claims for the paper with strength grade
1. Capture atlas, two patterns (Gemma 3 mid dip; Gemma 2 late decline). **Strong** within protocol.
2. Information in x, not in codes / reconstruction / other tokens / random maps, now also at the per-pair level, which a gain cannot
   explain (F3). **Strong.**
3. Sub-threshold (dead-zone) carrier: slin ≈ lin per pair on both models (F4). **Strong-provisional**: the negative-part and
   random-subset controls are missing.
4. High-rank. **Strong.**
5. Mean attenuation on both models; on Gemma 3 at mid depth also pair-specific information loss beyond any scalar (F2). **Strong for
   Gemma 3** (27/27); "pure attenuation" holds only on Gemma 2.
6. "s* = 1/capture" as a law. **Downgrade** to "near-linear response" (F1). Report the curvature as a finding about the readout.
7. Residual-deficit law, ρ ≈ 0.2–0.35 for slin (F5). **Moderate**: 15 cells, needs a cross-cell model test.
8. Negatives (label-free subspaces, gains, difference loss; KL small). **Strong** (unchanged).

## (5) What is missing for an A* paper (ranked; compute estimates)
1. **The negative-pre-activation and random-latent-subset controls for slin** (decides whether "sub-threshold" is a mechanism or a
   restatement of "x"). Same harness add-on as slin, Gemma 3 L13/L15/L17 and Gemma 2 L12/L18. About 2–4 GPU-h. This would change a
   headline conclusion, so it is worth one more run.
2. **A second SAE family with a different sparsity rule** (TopK/BatchTopK or ReLU+L1; e.g. Llama-Scope or a quickly trained TopK on
   Gemma 3 at L13/L15/L17), with the analogous "below-k" ridge. Without it, "JumpReLU thresholds" is one-family evidence. 10–25 GPU-h.
   It also crosses model and dictionary family, which F7 needs.
3. **Per-latent pre-activation statistics** (density near θ, dead-zone mass, n_switch per pair) on generic text and task spans, to test
   P3 quantitatively and predict capture label-free. Encoder forward only: 1–3 GPU-h. This is what makes the paper a "law" paper and
   not only an observational one.
4. Statistical hardening: hierarchical bootstrap over pairs, seeds and cells for every per-pair claim; report depth statistics as
   descriptive (n_eff 6–13). No compute.
5. A downstream consequence: attribution or feature-circuit fidelity measured where capture dips vs where it does not, e.g. whether
   SAE-feature patching localises the variable worse at L13–15. Medium value, 5–10 GPU-h; optional.
6. Scale: Gemma 3 4B or Gemma 2 9B at 3 layers. Valuable for an A* reviewer but costly (20–40 GPU-h). Do it only if 1–3 come back
   positive.
Not worth compute: more tasks of the same type, more gain variants, more label-free subspaces.
