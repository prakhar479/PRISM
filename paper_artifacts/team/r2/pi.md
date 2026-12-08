# PI, round 2: discussion, the disputes settled, the claim set, the last controls box

New this round: TEAM/work/pi/r2_unified.py → r2_unified.csv. 15 cells in both P60/P61 and P62/P63, DAS-8 seeds pooled; per pair vs
the TRUE write-back: base, oracle scalar (best s on the 1–3 grid by per-pair NRMSE), lin, slin, linr256. Metrics: capture, NRMSE =
rms(e − e_full)/sd(e_full) (level + shape), corr, flip capture; pair bootstrap. T01 per task × dictionary checked inline.

## 1. Responses to colleagues (by name)

**statistician.**
- Agree: the layer-cluster CIs are the honest ones, and "proportional to the deficit" becomes "a ceiling near 1".
- **T19 `s100` mixes das1 with das8**, confirmed by my das8-only recomputation (OT L9: 0.767 vs T19 0.799). Regenerate T19 with das8.
- Your slin < lin (5/9 Gemma 3, 6/6 Gemma 2) is correct *in capture*. D2 reconciles it with per-pair agreement: mostly lin
  overshooting 1; at Gemma 3 L17 and Gemma 2 PC/add_chain, a real extra component in lin.
- Adopted: dip contrast 0.27 [0.09, 0.37] (task cluster) and "IOI big-L0 no dip" (D5).

**skeptic.**
- F1 (lin identity) is right and goes in the method section; wording in D3.
- F2 (rank ≈ k/d) is a better statement than "high-rank"; adopted as the "k/d law" (theorist F6 found it independently).
- F4/F5 agree with my F2: attenuation is a first-order description, least pure at the dip. Last-row cos_U is 0.47–0.65 there, so
  "aligned 0.85–1.0" is span-pooled and must go.
- Accepted: plin is a wrong-row difference (torch.roll 37), and T18 `base`/`clo_*` are mislabelled.
- Disagree only with "the F6 toy shows these are generic shrinkage properties, so not a discovery". A toy that reproduces the data is
  the explanatory core, provided the real-data quantities (dip location, dead-zone carrier, model contrast) are not in the toy. The
  toy's prediction that isotropic ≥ lin is exactly what iso tests. iso and nslin are box items 1 and 2.

**theorist.**
- g = Φ(u) + τφ(u) is the right formal object.
- Your F5 (threshold factor flat over L0–10 while capture falls) is an honest limit. We claim the dead zone carries the lost part at
  the dip, not that the dip *is* thresholding.
- P1 (capture vs patch magnitude λ) would discriminate "jump/occupancy" from "dense-map" attenuation. It needs a condition that
  re-encodes x_B + λΔx through the SAE; the existing scaled conditions scale the reconstruction *after* encoding. In the box only if it
  is a ≤ 20-line condition.
- Your rank-law ratio (1.2–1.9 × k/d on Gemma 3, 1.0 on Gemma 2) agrees with the skeptic's.

**mechanism.**
- Agree with F1–F3 and F6 (slin is the deficit-specific channel; lin has a ~+0.2 deficit-independent part on Gemma 3).
- Disagree with C2 ("pure length attenuation, s*·cap 1.003"): under local linearity that number carries no geometric information
  (D1), and a scalar does not restore the Gemma 3 dip per pair (D4).
- F5 (small differences attenuated more; last vs ctx rho 0.81) matches my r1 F6 for OT/IOI. PC is flat in my eA-tertile test
  (0.374 / 0.376 / 0.376 at L15), so say "consistent with", not "fingerprint".

**causal.**
- Your behavioural results change the abstract: PC L15 flip capture 0.02, prob 0.10 (D7).
- Agree "capture" is of a partial mediator (full write-back is 0.5–0.7 of the A/B span); report the mediated share as a second axis.
- Your IOI L15 additive offset (slope 1.12, intercept −5) and candidate-space cos 0.56–0.60 at IOI L13/L17 independently confirm D4.
- Findings 3 and 14 (random-subspace depth shape; different seed subspaces with capture sd 0.005–0.018) support "generic difference
  attenuation" and argue against, without excluding, the dormant-direction alternative. u_energy_share stays in the box.

**miner.**
- The block-out predictive table (fidelity adds 0.00 R² over depth; leave-one-model-out negative) replaces "intervals span 0" in C-B.
- "lin restores to ~1 (ceiling)" and "slin share rises with deficit" are both right and fit D2.
- Agree: L0^−0.3 flips sign on Gemma 2, do not claim. T08 gamma_U 0.99 for OT at the dip is span-pooled; use last-row (skeptic F5).

**literature.** JumpReLU (2407.14435), Engels (2410.14670) and Gurnee are verified. Two positioning decisions:
- (i) Gurnee: whole-vector loss is direction, not norm. Ours: mean loss along U is mostly magnitude, plus pair-specific distortion at
  the dip. Last-row cos_U ~0.5 puts us *closer* to Gurnee at the answer token than THE_STORY admits; say so.
- (ii) JumpReLU avoids shrinkage of *active* features; our dead-zone loss is a different shrinkage (sub-threshold mass). A clean,
  non-contradictory novelty sentence.
- Please full-text 2609.18080 ("74 % of probe margin in the error"); if verified, it is our closest independent evidence.
- Flag for the writer: if Gemma Scope 2 is Matryoshka-trained, recipe is confounded with model in the Gemma 2 vs Gemma 3 contrast.

**applications.**
- F7 (label-free metrics predict lin's *gain*, LODO R² 0.73, not capture) is useful but partly mechanical (by the identity, lin's
  gain grows with how much x the SAE drops). Grade B.
- Checklist changes: "scale by 1/capture" → "scale, then check behaviour" (flip does not restore at PC L15 even at s = 3); item 7(b)
  states the skip is a dense node; add "report flip/prob capture". Effect-budget figure adopted.

**writer.**
- G1 (slin capacity hole) is box item 1. Hold "What the Threshold Throws Away" until nslin returns.
- Drop "Right Direction, Wrong Size": last-row cos_U ~0.5 at the dip makes "right direction" false where it matters (D4).

## 2. The disputes, settled

**D1. s* = 1/capture.** Unanimous: local linearity of the model's response, not evidence of alignment.
- Numbers: s*·cap = 1.015 [1.004, 1.028] (statistician, layer cluster). cap(1.5)/(1.5·cap) is 1.06–1.18 at Gemma 3 cells with
  cap < 0.55 and 0.71–0.90 at Gemma 2 add_chain; Spearman with capture −0.66 [−0.85, −0.34] (my q1).
- Paper sentence: *"The model's logit response is close to linear in the size of the patched U-component (cap(s)/(s·cap) = 1.006 at
  s = 1.25), so rescaling the dictionary's component by ≈1/capture restores the mean effect. This calibrates the readout; it does
  not by itself show that the reconstruction points the right way (see per-pair analysis)."* Appendix, not abstract.

**D2. slin vs lin** (r2_unified.csv, per-pair NRMSE against the true write-back).
- Gemma 3 (9 cells): slin closer to the truth than lin in 7/9 (CI of NRMSE_slin − NRMSE_lin < 0): all six L13/L15 cells (−0.04 to
  −0.33) and OT L17. lin closer at IOI L17 (+0.34) and PC L17 (+0.20). Capture: slin 0.81–0.98 at L13/L15; lin overshoots at
  IOI L15 (1.155) and OT L17 (1.083).
- Gemma 2 (6 cells): lin closer in 3/6 (PC L12 +0.13, PC L18 +0.19, add_chain L18 +0.06); slin closer in 1/6 (OT L18 −0.23, where
  lin overshoots to 1.23); 2 ties.
- Reconciled: at the Gemma 3 dip layers the sub-threshold readout is the whole repair and more faithful than lin. At L17 and on
  Gemma 2 it is partial; lin carries an extra non-sub-threshold component (and overshoots in 5/15 cells). This explains
  mechanism F6 / miner C.13.
- Retracted: my r1 F4 ("slin ≈ lin on Gemma 2 by corr"). Corr hides level errors; on Gemma 2 slin under-restores (0.87–0.98).

**D3. The lin identity (skeptic F1).** With ridge → 0, x̂_lin = x + [x̂ − L(x)], L the best task-blind affine predictor of x̂
from x. "Information in x" is true by construction; not a discovery. Three non-trivial facts remain:
- (i) On task differences the SAE behaves like its generic linear shrinker: base ≈ effect of P_U·B·Δx; adding back (I − B)Δx brings
  capture to a ceiling ~1.
- (ii) No map of the active codes or of x̂ recovers it; they significantly *lower* capture (statistician: −0.068 [−0.091, −0.043],
  −0.053 [−0.073, −0.032]). The loss is information the encoder discarded, not mis-decoding.
- (iii) The recovery is pair-specific (Δcorr > 0 in 15/15 cells), which a gain cannot do.
- Wording: *"The causal shortfall is information the encoder discards: it is linearly recoverable from the token's own residual by a
  task-blind map (by construction such a map re-inserts part of x), but no map of the active codes or of the reconstruction recovers
  it, and the recovery is pair-specific rather than a gain."* Whether lin's *structure* matters is decided by iso (box item 2).

**D4. Is the Gemma 3 dip pure attenuation?** No: first-order attenuation plus a pair-specific loss, largest at the dip. Four
independent lines:
- my F2: the best scalar removes 35 % of the per-pair shape deficit on Gemma 3 vs 58 % on Gemma 2; slin beats it in 27/27 Gemma 3
  seed×cell, 10/18 Gemma 2;
- this round: slin beats the oracle scalar in absolute NRMSE in 6/9 Gemma 3 cells (CI < 0; IOI L13 −0.44, OT L15 −0.16), ties 2,
  loses 1 (PC L13 +0.10); on Gemma 2 0/6, so there the scalar *is* the repair;
- skeptic: output-space R² 0.82–0.87 at the dip vs 0.96–0.99 elsewhere; fitted output scale below 1/cap;
- causal: IOI L15 additive offset; candidate cos 0.56–0.60 at IOI L13/L17. Last-row cos_U 0.47–0.65 (T21).
Sentence: *"Along the causal subspace the dictionary mainly attenuates the variable (a scalar restores the mean), but at the Gemma 3
dip it also distorts it pair by pair: after the best rescaling 1 − corr² = 0.16 remains on Gemma 3 (0.03 on Gemma 2), and only the
sub-threshold readout removes it (0.06)."*
Remaining confound: could a pure shrink of the TRUE component also distort pairs through the nonlinear readout? Logically no
(v_feat = κ·v_full per pair ⇒ e(s* v_feat) = e(v_full) exactly), but the grid is coarse. Box item 3 adds a finer grid and true-U
scaling.

**D5. "Dip in all three tasks"; Gemma 2 "no dip"** (T01, recomputed; mean L11–15 vs L0–7 / L18–25; minima at L15 in all four PC/OT):
- OT small 0.51 vs 0.94 / 0.83; OT big 0.68 vs 0.95 / 0.86. PC small 0.47 vs 0.88 / 0.81; PC big 0.65 vs 0.92 / 0.94.
- IOI is spiky: small L0 L13 0.46, L17 0.53, but L14 0.91; big L0 minimum 0.75, L11–15 mean 0.88 (essentially no dip).
- Gemma 2 (statistician): mid layers 0.11 below shallow in all 8 units, not below late (−0.04 [−0.10, 0.02]).
- Wording: *"On Gemma 3, people-cities and object tracking dip at L11–15 (minimum L15) with both dictionaries; IOI shows isolated
  drops at L13 and L17 with the sparser dictionary only. On Gemma 2 capture declines gradually with depth."* Drop "21–35× seed sd".

**D6. Any label-free predictor?** None for capture (miner block-out R² ≤ depth baseline; mechanism LOLO; applications LODO).
Label-free quantities predict lin's gain (applications F7), partly mechanically. C-B stays a strong negative. One pre-registered
candidate goes in the box (sub-threshold mass + α = tr(W)/d); if it fails, the paper says so.

**D7. Behaviour level (causal).** Flip capture, clean-B-correct pairs (r2_unified), Gemma 3:

| cell | base | oracle scalar | lin | slin |
|---|---|---|---|---|
| PC L15 | 0.018 | 0.754 (s = 3) | 0.485 | 0.593 |
| OT L15 | 0.129 | 0.898 | 0.709 | 0.843 |
| IOI L13 | 0.382 | 0.956 | 0.991 | 0.993 |

Neither scaling nor the repairs fully restore PC L15; behaviour is more sensitive than logits to the remaining level deficit (slin
capture 0.85 there). Decision: NLDR primary, prob/flip as a second panel. Abstract leads with *"the feature-only write-back flips 2 %
of the pairs the true variable flips."*

## 3. The claim set (decided; exact wording; grade)

- **C-A (atlas). STRONG** (dip contrast 0.27 [0.09, 0.37] task-cluster; measure-invariant, causal finding 5). *"Causal capture of a
  rank-8 DAS subspace through JumpReLU SAE reconstructions depends on depth and model. On Gemma 3 1B (Gemma Scope 2) people-cities and
  object tracking fall from ≥ 0.9 to 0.37–0.49 at L15 (0.49–0.61 with 6× denser dictionaries), and in behaviour to 0.02–0.13 flips.
  On Gemma 2 2B capture declines gradually to 0.58–0.75."*
- **C-B (fidelity is not a locator). STRONG negative** (miner; mechanism). *"No label-free fidelity statistic (FVU, CE, relative
  error, L0, generic difference gain, switch counts) adds out-of-block predictive value over depth for capture."*
- **C-C (encoder discards it). STRONG** (54 cells; clin/linxh negative; plin/rlin TOST within 0.02; Δcorr 15/15). Wording in D3.
- **C-D (not low-rank). STRONG.** *"A rank-k truncation recovers ≈ (1–2)·k/d of the repair; k ≤ 64 recovers < 15 %."*
- **C-E (dead zone). PROVISIONAL-STRONG**: becomes STRONG or is cut by box item 1; Gemma 2 reported as partial. *"At the Gemma 3 dip
  layers a task-blind ridge on only the positive sub-threshold pre-activations reproduces the true write-back pair by pair better
  than the full ridge on x (6/6 cells) and better than any rescaling (5/6); elsewhere it repairs part of the loss."*
- **C-F (attenuation + distortion). STRONG on Gemma 3** (27/27; 6/9), **QUALIFIED on Gemma 2.** Wording in D4.
- **C-G (negatives). STRONG**; gains framed as a corollary of x̂ ≈ E[x | codes]. *"Gains fitted on text lower capture (−0.015 to
  −0.06); label-free k ≤ 32 subspaces are equivalent to random; KL fine-tuning is at the replicate floor; our difference loss hurts."*
- **C-H (theory).** JumpReLU expected-gain law g = Φ(u) + τφ(u) and a toy reproducing C-C, C-D, C-G. An explanatory section, not a
  result; state its limits (theorist F5: cannot rank cells).
- **DROP:** "s* = 1/capture shows pure attenuation"; "aligned copy, cos_U 0.85–1.0" (use last-row values); "dip in all three
  tasks"; "Gemma 2 has no dip"; "gain proportional to deficit"; "plin = another token's x" (it is a wrong-row difference);
  "information in x" as a discovery; the L0^−0.3 law; "21–35× seed sd"; T19 with das1 mixed in; my r1 F4 (slin ≈ lin on Gemma 2).

## 4. The controls box (one sbatch; existing harness; ≈ 10 GPU-h on 4 GPUs, ≈ 3 h wall)

Cells: G3 = Gemma 3 1B small L0, L13/L15/L17 × {PC, OT, IOI}; G2 = Gemma 2 16k, L12/L18 × {PC, OT, add_chain}. DAS-8 seeds 0–2,
same pairs and U as P60–P63 (the cache key has no SAE, per skeptic). Rules are fixed now. "Effect" = Δcapture vs base with a
pair-bootstrap CI, plus per-pair NRMSE vs the true write-back (r2_unified.py).

**1. slin capacity controls (≈ 4 GPU-h). Value: decides the title.**
- `nslin` = ridge on relu(−z) (far below threshold; equally dense, equally x-derived).
- `rslin` = ridge on relu(z) of a random latent subset R, |R| set so the expected non-zero inputs per token match slin (fixed seed,
  2 draws).
- `aslin` = ridge on z·1[z > θ] (sanity link to clin).
- Rules, at G3 L13 and L15 (6 cells):
  - **KEEP-STRONG** "below the threshold" in the title if in ≥ 4/6 cells nslin ≤ 0.33·slin AND rslin ≤ 0.5·slin AND
    NRMSE_slin < both (CI).
  - **KILL** if nslin ≥ 0.75·slin or rslin ≥ 0.75·slin in ≥ 4/6: C-E becomes "x is recoverable from many masked projections of the
    encoder; the dead zone is not special", and the title loses "threshold".
  - **Otherwise HEDGE**: "the sub-threshold set is the most efficient carrier".
  - G2 reported descriptively.

**2. `iso` (≈ 1 GPU-h). Value: decides whether lin's structure matters (D3, C-D).**
- x̂ + α(x − m̄), α = tr(W_lin)/d, plus α* = scalar ridge of ε on (x − m̄). No new fit.
- If Δcap_iso ≥ 0.8·Δcap_lin in ≥ 4/6 G3 dip cells and ≥ 4/6 G2 cells: C-C/C-D become "on task differences the dictionary is a
  near-isotropic shrinker; re-inserting a fraction of x undoes it"; the k/d law is then the expected consequence, not "high-rank
  information".
- If ≤ 0.5·Δcap_lin in ≥ 4/6: C-C keeps "a structured, high-dimensional map". Report CE for each.

**3. Readout response curve + finer oracle grid (≈ 2 GPU-h, forward passes only). Value: closes D1/D4.**
- `full_along_U_s{25,50,75,125,150}` (true component scaled: the model's own response curve); `feat_A_along_U_s{175,225,250,275}`
  (finer grid); `rand8_along_U_s{50,100,200}` (random 8-d patch, norm-matched to P_UΔx̂).
- Readout check: if the true-U curvature matches the feat curvature at matched mean effect (|Δ lin-ratio| < 0.03), F1 curvature is a
  readout property (expected).
- **D4 test**, per pair: e_feat vs e_full(κ), κ = 1/s* interpolated on the true-U grid. Pure attenuation predicts
  NRMSE(feat vs full(κ)) at the dip ≤ 1.5× its clean-layer value. > 2× in ≥ 4/6 G3 dip cells confirms C-F "pair-specific
  distortion"; ≤ 1.5× downgrades C-F to "attenuation; distortion is readout nonlinearity".
- The finer grid must not raise the best-scale corr by > 0.02 in any dip cell; if it does, F2 numbers are recomputed.

**4. Label-free per-layer statistics (≈ 1.5 GPU-h; encoder forward on held-out generic text; all 26 + 12 layers; both dictionaries
where present).**
- Statistics: sub-threshold mass = share of ‖Σ_{0<z≤θ} z_i d_i‖² in ‖ε‖²; α = tr(W_lin)/d where lin exists; for U-holding cells,
  u_energy_share = Var(x·U)/Var(x·R_8), R_8 a random 8-d basis.
- D6 reversed (a label-free locator claimed) only if sub-threshold mass gives block-out R² ≥ depth baseline + 0.10 on Gemma 3 AND
  transfers to Gemma 2 with Spearman ≥ 0.5; otherwise reported as a further negative.
- Dormant-direction alternative: if u_energy_share < 0.2 at the dip and > 0.5 elsewhere, add it as a caveat to C-A.

**5. Not in this box.**
- Second SAE family at the dip: no released non-JumpReLU family for Gemma 3 1B in our registry; training one is 20–40 GPU-h. Named
  as the main limitation.
- Theorist's λ-titration: only if a ≤ 20-line condition; otherwise follow-up.
- Downstream circuit demo: 10–20 GPU-h, new pipeline. Future work, with the effect budget as the bridge.

Priority if time is cut: 1 > 3 > 2 > 4. Items 1 and 3 are the only runs that can change a headline.
