# skeptic — round 1 (adversarial review + code audit)

Scripts and outputs: TEAM/work/skeptic/a1_scaling.py, a2_tables.py, a3_pairs.py (+a3_pairs.csv), a4_scaled_cand.py, a5_toy.py, a6_boot.py (+a6_boot.csv).
Inputs: paper_artifacts/tables T01, T18, T19, T20, T21; res/x9 P60/P61 per_pair.parquet. Repo read-only; nothing edited.

## 0. Code audit verdict (short)
No label leakage, no fit/test overlap, and no layer-dependent selection found. The real problems are interpretive, plus one mislabelled control and one mislabelled table column.
- **Fit/test disjointness holds.** DAS, mean errors and cov-noise are fitted on `split=="train"` pairs (run.py:639, 646). Test pairs are `split=="test"` (run.py:957). `bun.fitset.assert_disjoint(test ids)` is called before stage 3 (run.py:970). The add-on maps are fitted only on generic text chunks (run.py:477-502 -> dicts.py:442-520). No task row enters them.
- **U is the same for every dictionary.** The DAS cache key is (spans, fitset, k, epochs, lr, seed, model), with no SAE in it (run.py:715-721). So base, lin, slin, rlin… are all scored against the same U. That comparison is fair.
- **The pair filter cannot make a depth pattern.** f_pilot is behavioural (clean A/B top-1 and logit difference, tasks.py:267-274). It is computed once per task (run.py:618-629), so every layer sees the same test pairs (T01: n=150/450 at every layer). The `no_effect` gate (make_atlas.py:31,58: full NLDR<0.15 or <= random p95+0.05) removes **0** of 252 atlas cells (T01 `no_effect` sums = 0).
- **Ratio of means.** capture = NLDR(feat_A_along_U)/NLDR(full_along_U), with NLDR a ratio of means (metrics.py:65-74; make_pilot.py:113-129). This is stable here because full NLDR is >= 0.29 everywhere in T01. Across layers, Spearman(capture, full_nldr) runs from -0.29 to +0.67 depending on model×task (a2_tables.py). The denominator does not drive the dip.
- **Yes, lin/slin read x_A, the clean run's own residual, at patching time.** Stage 2 decomposes x_A and x_B separately with the add-on dictionary (stages.py:250-251). `AddonDict.decompose_rows` returns x̂+A(x), ε−A(x) computed from that row's own x (dicts.py:383-389; lin at :358-359). Since x̂'_B+ε'_B = x_B, the condition is
  `feat_A_along_U(lin) = x_B + P_U[(x̂_A − x̂_B) + (x_A − x_B)W]` (conditions/__init__.py:300-301).
  So the "features-only" write-back literally contains P_U(Δx W), a linear image of the very difference whose effect is the denominator (full_along_U = x_B + P_U Δx, :308-309). This is not label leakage: W is fixed and task-blind. But it leaves the features-only world by construction. Whether capture(lin) measures "information recovered" or "x partially re-inserted" is the central question (F1, F2).
- **plin is mis-described.** The doc says it is "lin's map on the x of a different row… no relation to this token" (dicts.py:64, 356). The code is `torch.roll(x32, 37, 0)` applied separately to x_A and x_B rows of the same shard (stages.py:250-251). The patch therefore injects **(x_A−x_B)W of the row 37 positions earlier**: another pair's, or the same pair's at another position, with wrap-around at shard starts. plin is a "wrong-row difference" control, not a "same marginal" control. Its result (≈0) still stands; the sentence in THE_STORY §1/§5 must change.
- **T18 column mislabel.** In T18_final_ladder_*.csv the column `base` holds the dictionary name, not base capture (make_repair.py:202). Also, `clo_*` is closure of the whole-residual GAP (full_A vs feat_A_errB; make_repair.py:45-65), while `d_*` is the change in along-U capture (:104-107). These are two different metrics in one table. clo_lin reaches 1.90 and 2.16 (P62 OT L17, P63 OT L18) because the gap is small there. Anyone reading "clo" as capture closure will be misled.

## 1. Findings
**F1. Algebraic identity: lin = x minus the SAE's own nonlinear residual.** Take ridge→0 in fit_addon (dicts.py:477-487). Then W = I − B, where B = Cov(x)⁻¹Cov(x, x̂) is the best affine predictor L(x) of x̂ from x. Substituting into x̂+xW+c gives
`x̂_lin(x) = x + [x̂(x) − L(x)]`.
Under the patch, Δx̂_lin = Δx + (Δx̂ − BΔx). So capture(lin) − 1 is the effect of the SAE's deviation from its generic linearisation, and the restoration is guaranteed to the degree that Δx̂ ≈ BΔx along U. "The information is in x" is therefore true by construction. The non-trivial content is narrower: **on task differences along U, the SAE behaves like its generic linear shrinker B (gain < 1)**. That is the same fact as the attenuation result (C17), not an independent line of evidence. The ridge (λ = 1e-2·mean var, dicts.py:44, 481) pulls W toward 0 in low-variance directions, so restoration is partial. Source: algebra; checked in the toy (F6).

**F2. lin's rank curve follows the isotropic k/d law, so "high-rank" means "U is generic with respect to lin's spectrum".** Truncate W to rank k. For an isotropic map W ≈ αI, an 8-dim U that is generic with respect to W's singular vectors predicts d_linr_k/d_lin ≈ k/d. Measured (T18, median over cells; d = 1152 for Gemma 3 1B, 2304 for Gemma 2 2B):

| model | k=16 | k=64 | k=256 |
|---|---|---|---|
| Gemma 2 (P63, 6 cells) | 1.02 | 1.22 | 1.25 × k/d (range at 256: 0.10-0.23 vs k/d 0.11) |
| Gemma 3 (P62, 9 cells) | 3.1 | 1.9 | 1.4 × k/d |

So U is only mildly enriched in lin's top singular directions. Most of lin's action along U is consistent with a near-isotropic partial identity (re-inserting a fraction of x). **Missing control:** x̂ + α(x − m̄) with the scalar α = tr(W)/d. This is a gain on x, not on x̂; all the gain add-ons act on x̂ (dicts.py:347-353). If this control restores capture as much as lin, "high-rank information" collapses to "partly undoing the dictionary".

**F3. "s* = 1/capture" is close to a tautology under local linearity; it does not test alignment.** If D(x_B+δ)−D_B is linear in δ, then NLDR(s·P_UΔx̂) = s·NLDR(P_UΔx̂), and s* = 1/capture follows for ANY write-back with a positive projection on the gradient, aligned or not. Local linearity holds in the data: NLDR(s=1.25)/(1.25·capture) has median 1.026 (P60, 18 cells) and 0.986 (P61, 12 cells). Over the full grid NLDR is concave: NLDR(3)/(3·cap) has median 0.88 / 0.91, and the quadratic coefficient is < 0 in 25/30 cells. corr(s*, 1/cap) = 0.949 / 0.941 and median s*·cap = 0.98 / 1.01 reproduce THE_STORY's numbers, but those numbers are what linearity alone predicts. (a1_scaling.py on T19.)

**F4. Output-space test of "aligned, uniformly shrunk": good at clean layers, a 13-18 % residual at the Gemma 3 dip.** Test: does the scaled features-only write-back reproduce the full write-back over ALL candidate-answer logits, not just D?
- Method: centred candidate-logit shifts vs clean_B, P60/P61, das8 seeds pooled. R² = 1−|c_full − c_feat(s)|²/|c_full|², taking the best s on the 1-3 grid.
- Gemma 3 dip: PC L15 0.816 [0.801, 0.830]; PC L13 0.845 [0.830, 0.861]; OT L15 0.871 [0.862, 0.880]; IOI L17 0.891.
- Clean layers: OT L9 0.964; IOI L9 0.988; Gemma 2 0.92-0.996.
- With a least-squares scale instead of the grid: R² 0.70-0.79 at the dip vs 0.93-0.996 elsewhere. A pair-shuffled null gives 0.001. Spearman(capture, R²) = 0.83 over 30 cells.
- The fitted output-space scale is below 1/capture at the dip (OT L15: 1.83 vs 2.67; PC L15: 1.60 vs 2.67). The A-vs-B contrast is shrunk MORE than the rest of the candidate shift, which rules out pure uniform attenuation.
- CIs: pair×seed bootstrap with best-s selection inside each resample (a6_boot.py). Slightly narrow, because the 3 seed rows of a pair are not independent.
- Verdict: attenuation is a good first-order description, and it is least "pure" exactly where capture is lowest.

**F5. At the answer token the reconstruction is NOT aligned along U at the Gemma 3 dip.** In T21 (P60, last-token row), cos_U is 0.52 (OT L15), 0.47 (PC L15), 0.57 (OT L13), 0.61 (PC L13), 0.65 (PC L11), with length_U ranging 0.22-1.15. The "cos_U 0.85-1.0" in THE_STORY §3 is pooled over the span and dominated by context rows. For OT, context rows carry >= 99.4 % of the Δx energy (dx_energy_share of `last` = 0.000-0.006) and are reconstructed almost perfectly (γ_U ≈ 1.0, cos ≈ 1.0). So OT's dip is driven by a component holding < 1 % of the difference energy, where the copy is both short and rotated. Gemma 2 is similar: early-layer last-row cos_U is 0.35-0.46, yet capture is 0.81-0.97. "Aligned but short" is a span-level statement and must be qualified at the token the model reads.

**F6. A textbook toy reproduces the whole mechanism story with no task-specific ingredient.** Setup (a5_toy.py): d=96, 768 atoms, 2 % sparse exponential codes, a true-dictionary JumpReLU (θ=0.6), decoder calibrated so the regression of x on x̂ = 1.000 (as the fitted text gains ≈ 1 in R10). The task is minimal pairs that change one of 8 atoms by δ, with U = span of the 8 atoms. Results:

| | δ=0.3 | δ=1 |
|---|---|---|
| SAE capture (γ_U) | 0.655 | 0.747 |
| lin | 0.830 | 0.907 |
| isotropic x̂+α(x−m), α=tr(W)/d=0.244 | 0.898 | 0.990 |

At δ=0.3, linr4/16/32/64 recover 0.08/0.25/0.58/0.94 of lin's gain, vs k/d 0.04/0.17/0.33/0.67.
So these all follow from regression dilution of a thresholded (≈ conditional-expectation) code: gain-on-x̂ = 1 (so no gain on x̂ can help, C6), small differences attenuated (C17), lin restores (C7), rank curve ≈ 1.5-2 × k/d (C8), and an isotropic map on x restoring at least as much. This is a theory for the data, but it also tells a reviewer these may be generic properties of shrinkage estimators rather than a discovery about SAEs.

**F7. The causal estimator is fragile, and capture belongs to a partial subspace.**
- das1 vs das8 Spearman = 0.81 (n=30, T20). diffmean gives −4.3 … 1.06 (unusable).
- full NLDR of the rank-8 DAS subspace is only 0.29-0.52 for Gemma 2 OT and 0.44-0.69 for Gemma 3 OT (T01). Capture is the share of a subspace that itself carries about half the behaviour. The whole-residual "gap" is the only subspace-free metric.

**F8. "Gain proportional to deficit" (cap_after = 0.61 + 0.56·cap_before) shares noise between its axes.** cap_before appears on both sides, so measurement noise biases the slope toward 0 (and, in the gain-vs-deficit form, creates a spurious negative correlation). The effect is small because seed sd is ~0.01 (T01 capture_sd median 0.009-0.010). Report it with an errors-in-variables or split-half fit.

## 2. Alternative explanations (3 per headline) and which existing data separates them
1. **Gemma 3 mid-depth dip.**
   - (a) Gemma Scope 2 training artefact at those layers (one family).
   - (b) The causal component at the answer token has tiny energy mid-depth (F5), and any shrinkage reconstruction attenuates small differences most. PCA-256 also drops (S28), which favours (b) over "SAE-specific".
   - (c) Illusory or dormant DAS directions (Makelov et al., UNVERIFIED here: not fetched): U exploits low-natural-variance directions that no reconstruction keeps.
   - Separating data: (a) the P12 families/crosscoders at the dip; (b) T21 last-row energy and cos (supports b); (c) needs Var_generic(x·u) for u∈U vs random (not computed; CPU-only on cached spans).
2. **Fidelity does not predict depth.**
   - (a) Underpowered.
   - (b) Wrong scope: the dilution account predicts capture ≈ γ_U on small differences, so a U-restricted, small-difference FVU should predict even where global FVU cannot. γ_U tracks capture (C17), but that is near-tautological (F3).
   - (c) Layer-varying denominators. Ruled out: Spearman(cap, full) has no consistent sign.
3. **lin restores capture.**
   - (a) Partial re-insertion of x (F1, F2). Test: the isotropic control.
   - (b) Genuine recovery of nonlinear information. Would show as d_linr_k far above k/d (Gemma 3 is 1.4-3×, Gemma 2 ≈ 1×).
   - (c) Generic fidelity gain. Prior audit; KL-ft contrast 4.4 vs 0.3-2 capture per nat favours the paper.
4. **slin ≈ lin (the "dead zone").**
   - (a) Sub-threshold information specifically.
   - (b) Capacity: z·1[0<z≤θ] over 16k latents is a dense ReLU feature map of x, and with n ≫ d it linearly spans most of x. Any such map should then ≈ lin. slin's CE (0.122) beating lin's (0.15) fits (b): more features, more fit.
   - (c) Near-threshold "switching" latents only (fits S26).
   - Separating data: none existing. Needs a relu(−z) ridge ("nslin": equally dense, equally a function of x, NOT discarded by the threshold) and a density-matched random-latent subset.
5. **s* = 1/capture.**
   - (a) Aligned copy.
   - (b) Linearity tautology (F3).
   - (c) Partly rotated and saturating.
   - Separating data: F4 and F5 support (a) at clean layers and (c) at the dip.
6. **Gain add-ons fail.** Predicted by theory (x̂ ≈ E[x|codes] ⇒ regression of x on x̂ = 1), so this is a corollary, not a finding. Present it that way.

## 3. Requests / questions to colleagues
- **theorist:** formalise F1 + F6 (regression dilution of a thresholded code). Derive capture ≈ u^T B u-type predictions and the k/d law, and say whether lin's partial restoration matches ridge shrinkage of low-variance U directions.
- **statistician:**
  - Re-do "cap_after vs cap_before" with errors-in-variables (F8).
  - Proper pair-level (not pair×seed) bootstrap for F4.
  - Check whether Spearman(capture, R²_cand) = 0.83 survives a block bootstrap by layer.
- **mechanism:** reconcile "cos_U 0.85-1.0" with last-row cos_U 0.47-0.65 at the dip (F5). Which statistic goes in the paper? Also: is there any position-resolved capture (P30 `_last`/`_ctx`) at the same dip cells to check that OT's capture comes from the last row?
- **causal:** can you get Var_generic along U (or atom_r2 / dx energy) to test the dormant-direction alternative? Do you accept that diffmean's failure (F7) makes C1 single-estimator?
- **writer:**
  - Fix the plin sentence (THE_STORY §1, §5; dicts.py:64).
  - Stop calling s*=1/capture evidence of alignment (cite F3/F4 instead).
  - State the lin identity (F1) upfront, so a reviewer cannot "discover" it.
  - Rename or explain T18 `base`/`clo_*`.
- **pi:** decide whether the isotropic-on-x control and the relu(−z) slin control get the last compute (§5). They are the only runs I think could change a headline.
- **miner / applications:** any existing run with an add-on that is a scalar multiple of x? (`pcx<r>` is an oracle projection of ε, `gain` acts on x̂; I found none.)

## 4. Claims and strength (my grading)
- **C1 atlas (capture 0.4-1.0, depth-dependent).** STRONG within DAS. Single estimator, and capture is of a partial subspace (F7). Code is clean.
- **C2 Gemma 3 dip.** MODERATE. It survives the filter and gate audit. The mechanism is answer-token, low-energy (F5). One dictionary family.
- **C3 fidelity does not predict.** WEAK/underpowered. Keep it as "not shown".
- **C6 no gain on x̂ fixes it.** STRONG but theoretically expected (F6). Frame it as a corollary.
- **C7 "information is in x" (lin).** As worded: TRIVIAL/OVERSTATED (F1). Reworded as "the loss is linearly undone by a task-blind map of x, but not by any map of x̂ or of the active codes": MODERATE. It becomes STRONG only if lin clearly beats the isotropic control (F2).
- **C8 high-rank.** MODERATE. Reword: "U is generic with respect to the repair's spectrum (rank-k recovers ≈ 1-3 × k/d)". That is a nicer quantitative statement than "high-rank".
- **C17 aligned + attenuated, s*=1/capture.** MODERATE at clean layers (R² 0.96-0.99); QUALIFIED at the dip (R² 0.82-0.87; last-row cos 0.47-0.61). The oracle-scaling correlation must not be presented as a test of alignment (F3).
- **C18 dead zone (slin).** WEAK-MODERATE. The capacity alternative is untested (§2.4).

## 5. What is still missing for A*, and compute (only runs that could change a conclusion)
1. **Isotropic-x control** `iso`: x̂ + α(x − m̄), α = tr(W_lin)/d (or α fitted by scalar ridge of ε on x). 3 lines in dicts.py and no fit cost. Stage 3 on the 15 P62/P63 cells: ≈ 1-2 GPU-h. Decides F2 / C7 / C8.
2. **slin capacity controls:** `nslin` = ridge on relu(−z), plus a density-matched random-latent subset of positive pre-activations. Fit is the same as slin (16k×16k ridge), so ≈ 3-4 GPU-h with stage 3 on the 9 Gemma 3 cells. Decides C18.
3. **Natural-variance check of U** (dormant-direction alternative): Var over generic tokens of x·u for u∈U vs random u, and the share of U in the top-PCs of generic Δx. CPU-only on cached spans/generic shards: ≈ 0 GPU-h, but needs the GPU box's caches.
4. **Paper-side, no compute:**
   - Report F4 (output-space R²) as the alignment evidence.
   - Report last-row cos_U.
   - Present F1 + F6 as the unifying theory (regression dilution). Turned from a weakness into a contribution, this is the most "insightful" result available. But the abstract must not claim a mechanism discovery that a 96-dim toy reproduces.

## 6. Three reviews I would write at an A* venue
**Review 1: soundness. Score 4/10 (weak reject).**
- Summary: a causal atlas of SAE capture of DAS subspaces, plus a ladder of repairs.
- Strengths: careful protocol (held-out DAS, 3 seeds, asserted disjointness), many negative controls, honest retractions.
- Weaknesses:
  - (i) The headline "information is in x" is an identity: the lin dictionary is x + (x̂ − L(x)) (F1). The patched "features-only" state contains P_U(x_A−x_B)W.
  - (ii) The nulls are weak: rlin (random Gaussian map) wrecks CE, and plin injects another row's difference (dicts.py:356). The obvious null, a scalar re-insertion of x, is missing, and the rank curve is ≈ k/d as that null predicts (F2).
  - (iii) "s* = 1/capture" follows from linearity (F3).
  - (iv) "Aligned" rests on span-pooled cosines; at the answer token cos_U is ~0.5 (F5).
- What would change my mind: the isotropic control failing where lin succeeds; slin beating a relu(−z) control.

**Review 2: novelty and significance. Score 5/10 (borderline).**
- Strengths: the first layer-resolved causal measure of SAE information loss on two model generations, with a clear Gemma 3 pattern; useful negative results (subspace repairs, gains, difference loss).
- Weaknesses: the mechanism (thresholded sparse codes attenuate small differences; gain-on-x̂ ≈ 1; a linear map of x restores) is regression dilution / shrinkage, reproducible in a 96-dim toy (F6). Engels et al. already showed linear predictability of the error (UNVERIFIED by me; cited in the repo). Two small models, one dictionary family each, three tasks sharing one dictionary per layer. No downstream consequence is demonstrated (e.g. a circuit or attribution conclusion that flips).
- Would raise if: the theory is made explicit and predictive (capture from a label-free, U-restricted small-difference gain), and it is shown on a second family or a larger model.

**Review 3: sympathetic. Score 7/10 (accept with revisions).**
- Strengths: rare rigour for interpretability (pre-registered rules, audits, retraction table); a falsifiable ladder; replication across models, tasks and dictionaries; output-space evidence that the loss is mostly a uniform shrink (F4: R² 0.96-0.99 off-dip).
- Requested:
  - Reframe the ladder as "linear vs nonlinear loss" rather than "where the information is".
  - Add the isotropic and relu(−z) controls.
  - Report last-row alignment.
  - Give the regression-dilution theory and the k/d rank law as the explanatory core.
  - Put the T18 metrics (gap closure vs capture change) in separate tables.
