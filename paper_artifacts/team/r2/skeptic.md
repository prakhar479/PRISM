# skeptic — round 2 (discussion)

New script: TEAM/work/skeptic/b1_iso_pred.py (T04 lin rows, layer-cluster bootstrap). Re-audit commands are inline in §2. Repo untouched.

## 0. What I concede, and what changed my mind
- **statistician §1.4 #11 is right.** T19 `s100` mixes rank-1 and rank-8 DAS (make_gain.py:195 `das_ests`). My round-1 F3 numbers came from T19, so they inherit this. The conclusion survives the statistician's das8-only recomputation (cap(1.25)/(1.25·cap) = 1.006, s*·cap = 1.015 [1.004, 1.028]). From now on I quote the statistician's numbers for F3.
- My a3/a4/a6 alignment analyses used das8 only (verified: they filter `estimator.startswith("das8")`). T18 is also das8-only: P62/P63 parquet contains only das8v2_kl_s0..s2 plus random.
- **causal #5 strengthens C1/C2 more than anything else.** The dip is LARGER under bounded behavioural measures (PC L15: NLDR 0.39, prob 0.10, flip 0.02), and the selection gate is exactly depth-invariant (#16). I withdraw any suspicion that the atlas is a metric or filter artefact.
- **The lin decomposition (new, b1_iso_pred.py) helps the team as much as it hurts.**
  - Fit on 58 T04 cells, 14 layer clusters: d_lin = 0.77 [0.44, 1.25]·FVU_base + 0.50 [0.34, 0.77]·deficit + 0.01 [−0.07, 0.10].
  - Per model: Gemma 3 (40 cells): 0.74·FVU + 0.45·deficit. Gemma 2 (18 cells, 4 clusters): 0.90 [−0.43, 3.37]·FVU + 0.76·deficit.
  - My round-1 identity F1 predicts the first term: an isotropic re-insertion x̂ + α(x − m) with α ≈ FVU (α* = tr Cov(x,ε)/tr Cov(x) = FVU when x̂ ≈ E[x|codes]) adds about +α to capture whatever the deficit.
  - So lin = (≈ isotropic un-shrinking, coefficient ≈ 1·FVU) + (a deficit-specific part, about half the deficit).
  - This is the quantitative form of **mechanism F6** (lin has a ~+0.2 intercept; slin tracks the deficit with intercept 0.05).
  - Prediction for the iso control, written before it is run: d_iso ≈ 0.75·FVU ≈ +0.12 to +0.20, with deficit slope ≈ 0.
  - If that holds, the deficit-tracking channel is real and NOT isotropic, which is good news for the "information" reading, provided it is carried by slin.

## 1. Attack on the emerging story ("information in x / sub-threshold / attenuation") and what survives

**A1. "Information in x" (lin) is true by construction. Only the CONTRAST is informative.**
- Identity (round 1, F1): lin's reconstruction = x + [x̂ − L(x)].
- miner #12 ("capture after lin saturates at ~1 regardless of start", median 0.98 g3 / 1.03 g2) is exactly what the identity predicts: the lin dictionary is close to x.
- So the restoration to ≈1 is not evidence of anything specific. What survives is the controlled contrast:
  - linxh −0.053 [−0.073, −0.032] and clin −0.068 [−0.091, −0.043] (statistician TOST table): maps of x̂ or of the codes do not restore and slightly hurt. theorist T6 gives a winner's-curse mechanism for the harm.
  - rlin and plin ≈ 0 (equivalent within ±0.01 / ±0.02).
  - pi F3: Δcorr per pair > 0 for lin/slin in 15/15 cells, |Δcorr| ≤ 0.013 for plin.
- **Survives (MODERATE-STRONG)**, worded as: "what the dictionary loses is a linear function of x that is not a function of x̂ or of the active codes".
- Does NOT survive: "information is in x" as a headline. Also, "lin recovers the information" must say "about half of lin's gain is deficit-specific" (b1).

**A2. pi F2/F3 (slin beats the best scalar per pair on Gemma 3, 27/27) does not discriminate between "information" and "re-insertion of x".**
- An isotropic map injects αΔx, which carries the true per-pair pattern. Its per-pair corr with full_along_U rises for free, exactly like lin's.
- So F2/F3 refute "gain-only / pure attenuation" (agreed; my F4 says the same: best-scale output-space R² is 0.82-0.87 at the dip vs 0.96-0.99 off-dip). They do not refute "lin/slin = partial re-insertion of x".
- **Request to pi:** add per-pair corr for the iso control to your q2 table when it runs.

**A3. "Sub-threshold carrier" (slin) is the weakest headline.**
- statistician #8: slin < lin significantly in 5/9 g3 cells and 6/6 g2 cells.
- Only 3 g3 and 2 g2 layer clusters, so the layer-level MDE is ≈ 0.18.
- slin reads 16,384 features against lin's 1,152/2,304 (§2.4).
- Two readings remain open:
  - **mechanism F6 / miner #13:** slin's share of lin's gain rises with the deficit (Spearman −0.88 g3, n = 9) and tracks it with ~0 intercept. That is the best evidence FOR a dead-zone-specific channel, and it fits b1 (the deficit-tracking half of lin).
  - **Capacity:** with n ≫ d masked projections, slin spans most of x. Ridge on z·1[0 < z ≤ θ] could then be "lin through a mask" (pi H-T2, theorist T4).
- **Survives only as QUALIFIED until the §3 controls.**
- theorist's T4 Jacobian argument is a correct derivation of why slin should work. It does not show that slin works BECAUSE of the threshold. Its toy has lin > slin at low τ, so the carrier depends on τ: the theory itself says the result is threshold-regime-dependent.

**A4. "Attenuation along U".**
- Contested inside the team. mechanism F3/F8 ("pure length, 79-90 % of log γ_U variance is length", s*·cap 1.003) vs pi F2, causal #9 (IOI is an offset: slope 1.12, intercept −5.08 logits), theorist F2/F3 (γ_U does not rank cells: Spearman 0.34 [−0.09, 0.74]; cos·length decomposition poor), and my F4/F5 (last-row cos_U 0.47-0.61 at the dip; output-space residual 13-18 %).
- **To mechanism:** your 79-90 % is a decomposition of variance ACROSS cells. It does not test per-pair or per-output alignment within a cell, so it does not contradict the residual pi and I find.
- Also, s*·cap ≈ 1 holds for a misaligned write-back too (statistician #12, theorist M4, pi F1, all independently).
- **Survives as:** "to first order an attenuation of the mean (cell-level shrink factor ≈ capture); at the Gemma 3 dip a further 13-18 % of the output-space effect (and 16 % of per-pair variance, pi F2) is pair-specific distortion that no scalar removes".
- "Pure attenuation" and "aligned copy" must go.

**A5. Survives my attack essentially intact:**
- The atlas (C1).
- The Gemma 3 dip for small-L0 dictionaries: statistician contrast 0.27 [0.09, 0.37]; causal behavioural replication; gate invariance. Caveat (statistician #15): the IOI big-L0 dictionary has no dip.
- The negatives (gains significantly harmful; label-free subspaces ≈ random).
- The k/d rank law: theorist F6 and my round-1 F2 found it independently with identical numbers.
- miner's honest negative (no label-free locator; leave-block-out R² of fidelity ≤ depth²).

## 2. Code re-audit of what colleagues claim

**2.1 T18 column definitions** (make_repair.py:66-107, 173-205):
- `base` = base dictionary NAME (not a capture).
- `d_<addon>` = mean over the cell's rows of dcapture = capture(addon) − capture(base dictionary). Here capture = mean over the das8 seeds of NLDR(feat_A_along_U)/NLDR(full_along_U), computed by capture_table with n_boot = 20 (:69-72).
- `clo_<addon>` = closure_ref = (NLDR(feat_A_errB|addon) − NLDR(feat_A_errB|ref)) / (NLDR(full_A) − NLDR(feat_A_errB|ref)), with ref = the first non-add-on, non-klft dictionary of that (task, layer) (:45-65, 75-79, 94-100). It is the WHOLE-RESIDUAL GAP, not capture, and it is NaN if the gap < GAP_MIN.
- `rank50` = smallest tested linr k with d ≥ ½·d_lin.
- `verdict` follows the ladder() rules (:177-200).
- There is no base-capture column. Anyone computing "after = base + d" from T18 must join T04/T01.

**2.2 plin** (dicts.py:356-357):
- Confirmed: torch.roll(x, 37) runs within each stage-2 shard, separately on the x_A and x_B arrays (stages.py:250-251). It injects (x_A − x_B)·W of the row 37 earlier in the shard, wrapping at shard starts.
- statistician's IOI L13 g3 plin = +0.047 [0.044, 0.051] (9 % of lin) fits this. IOI spans are short, so row −37 is another IOI pair's difference, which carries the same name-swap structure. plin is therefore a "wrong-pair difference" control.
- Its being ≈ 0 elsewhere is still informative. The docstring and THE_STORY must say what it is.

**2.3 Same rows for every rung?** Yes.
- addon_map calls `_capped_shards(generic entry, ADDON_MAX_ROWS = 262,144)`: the FIRST shards of the cell layer's generic residual entry, identical for every add-on of that layer and base (run.py:454-463, 489-502).
- Generic fit set: pile10k_6000x128_skip100(_g3).json, 6000 windows, skip_docs = 100, skip_positions = 4. So 262,144 rows ≈ the first ~2,114 windows.
- Only mlp/cmlp hold out 10 % internally (dicts.py:652). Every ridge rung (lin, linr, rlin, plin, slin, clin, linxh) is fitted on all 262,144 rows with no internal hold-out.

**2.4 Effective degrees of freedom and overfitting.**
- Parameter counts (outputs = d):

| model | lin params | slin params (16k dict) | rows per input feature |
|---|---|---|---|
| Gemma 3 (d = 1152) | 1.33M | 18.9M (14×) | lin 228, slin 16 |
| Gemma 2 (d = 2304) | 5.3M | 37.7M (7×) | lin 114, slin 16 |

- reg = 1e-2 × mean diag of EACH rung's own centred feature covariance (dicts.py:481, 629). So the shrinkage strength is not matched across rungs.
  - For slin the mean diagonal is dominated by the frequently-positive latents. Rarely-positive latents are shrunk to near zero.
  - The effective df Σσ_j/(σ_j + reg) is unknown (no fit info stores it; slin's info has only n_codes, dicts.py:635).
- Overfitting cannot explain slin's out-of-sample wins, for two reasons:
  - Task spans are out of distribution for the fit.
  - **PF CE is on held-out documents.** I verified the eval set pile10k_100x128(_g3) (100 docs, skip_docs = 0) against the fit set (skip_docs = 100): 0 identical windows out of 6000, and 0 of the first 2,120 fit windows share any 16-gram with the eval set (both tokenizers). So slin's CE 0.228 → 0.122 is a genuine held-out gain.
- What remains is a CAPACITY confound (14× parameters), not an overfitting one. Any comparison "slin vs X" must be df-matched (§3).

**2.5 nslin pitfalls** (pi's and my round-1 "relu(−z)" proposal) — I now think relu(−z) is a BAD control.
- With L0 ≈ 20 of 16,384, most pre-activations of most latents are probably negative (b_enc < 0 is typical; unmeasured, needs the box).
- Then relu(−z) ≈ −z = −(xW_enc + b) on most entries, which is nearly affine in x. Ridge on it ≈ zlin = lin (batch 5: zlin == lin to 0.01).
- It would "repair" for a trivial reason, and nslin = slin could not distinguish capacity from mechanism.
- Its Gram matrix is also near-rank-d (an affine image of x plus sparse corrections), while slin's is a genuinely masked, high-rank Gram.
- **Use the mirror band (§3.2a) instead.** Keep relu(−z) only as a reported sanity rung, like zlin.

**2.6 Fidelity of the controls.** rlin's CE +1.1 (T22) means it is a "broken reconstruction" null (statistician, prior audit). The iso control has a sensible CE (it is a shrink toward x), so it is the fair null for lin.

## 3. Control designs that cannot be gamed

General rules:
- Every rung is fitted on the SAME 262,144 generic rows. The scalar or reg is chosen by a pre-declared formula, never tuned on capture.
- Evaluate on all 15 P62/P63 cells (the 9 g3 cells are the primary test) with the 3 das8 seeds.
- Report: d_cap (layer-cluster CI), per-pair Δcorr (pi), output-space R² (my F4), held-out PF CE/FVU, and held-out generic R²(ε | features) on a 10 % row hold-out.
- Report ALL cells. The verdict rule is fixed now (below).

**3.1 iso (is lin more than un-shrinking x?)**
- iso: A(x) = α(x − m_x), with α = tr(Ce)/(tr(C) + d·reg), reg = 1e-2·mean diag(C), C = Cov(x), Ce = Cov(x, ε). This is the scalar ridge of ε on x, with lin's exact normalisation.
- Report-only variant iso_tr: α = tr(W_lin)/d.
- One-line add-on in dicts.py next to lin; the fit reuses `_moments`.
- Prediction (b1): d_iso ≈ 0.75·FVU (≈ 0.12-0.20), deficit slope ≈ 0.
- **Convinces me lin carries non-isotropic, deficit-specific information if BOTH hold:**
  - (i) at the 6 g3 dip cells (L13, L15), d_lin − d_iso ≥ 0.15 with layer-cluster CI > 0;
  - (ii) across the 15 cells the slope of (d_lin − d_iso) on deficit has CI > 0.
- **If d_iso ≥ 0.8·d_lin at the dip,** lin's effect is "partially undoing the dictionary". The ladder must then be reframed (§5c).

**3.2 slin specificity (dead zone vs capacity).**
- Shared rules: same encoder z = xW_enc + b_enc, same rows.
- Matched density: the mean nonzeros per row equal slin's ±10 % on generic text, achieved by choosing the band edge (one scalar per dictionary, set on generic text).
- **Matched df:** choose reg per rung so that df(reg) = Σσ_j/(σ_j + reg) equals slin's df ±5 %, computed from each rung's own Gram eigenvalues. This replaces the same-λ rule, which is NOT a match (§2.4).
- Controls:
  - (a) **mirror band**: features z·1[−κθ ≤ z < 0] (sign-flipped). Same latents, same per-latent scale, κ set for density. Discarded by the JumpReLU like slin, but far from the switching region. The dead-zone/switch theory (theorist M1: g = Φ(u) + τφ(u), dominated by z near θ) predicts mirror ≪ slin. Capacity predicts mirror ≈ slin.
  - (b) **near/far split of slin**: z ∈ [½θ, θ] vs z ∈ (0, κ′θ), with κ′ set so the two bands are equal in count. The theory predicts near ≫ far.
  - (c) **random-latent halves**: slin on a random half of the latents (3 draws) and its complement. A distributed/high-rank carrier predicts ≈ ½ each. If a half gives ≈ all, the gain is not distributed.
  - (d) **random-encoder dead zone (RF)**: R = Gaussian n × d rows normalised like W_enc; b_R and θ_R set so the per-unit positive rate and sub-threshold density match the SAE's quantiles; features relu-band of xR + b_R below θ_R. Tests whether the SAE's encoder directions matter at all.
- **Convinces me of "dead zone, not capacity" if ALL hold:**
  - slin ≥ 2× mirror;
  - slin ≥ 2× RF at matched df and density, at the g3 dip cells, with layer-cluster CIs separated;
  - near ≥ 1.5× far;
  - across all rungs, d_cap is NOT predicted by R²(ε | features) alone: slin's residual from the rung-wise fit of d_cap on R²(ε|·) > 0.1.
- **If RF or mirror ≥ 0.8·slin:** the claim becomes "any rich nonlinear read-out of x restores capture; the dictionary's codes do not". That is still true and still useful, but it is not "sub-threshold".
- Cost (my estimate): 4 more 16k×16k ridge fits per layer for 5 layers, plus stage 3 on 15 cells × ~6 rungs. About 4-6 GPU-h.

**3.3 scaled-true-U (statistician) and magnitude titration (theorist P1 / mechanism P2) — the attenuation tests.**
- (a) `full_along_U_s{p}` = x_B + (p/100)·P_U(x_A − x_B), p ∈ {25, 50, 75, 100·cap_cell}. The matched-magnitude test compares feat_A_along_U with the TRUE component shrunk to the same mean size:
  - per-pair corr and candidate-space R² between feat(s = 1) and full(p = 100·cap);
  - under pure attenuation they are at the reproducibility ceiling (per-pair corr 0.995+, pi F2);
  - this avoids the saturation asymmetry of scaling feat UP (NLDR is concave by s = 3: statistician 0.77, my 0.88).
- (b) Titration: `feat_lambda` = x_B + P_U[x̂(x_B + λΔx) − x̂(x_B)], to be compared with full_λ = x_B + λP_UΔx, for λ ∈ {0.25, 0.5, 1, 2, 4}.
  - Needs new rows: the SAE run on interpolated residuals. Cheap: spans are cached.
  - **Dead zone predicts** capture(λ) rising monotonically (theorist M1(d)): at u = −2, gain 0.13 → 0.98 as δ goes 0 → 4σ.
  - **Fixed shrink or rotation predicts** flat.
  - Pre-declared: "dead-zone signature" = capture(4) − capture(0.25) ≥ 0.2 in ≥ 5 of the 6 g3 dip cells.
  - This is the single cheapest experiment that could FALSIFY the threshold mechanism. I rank it first with iso.

## 4. Weak points no control in the box can fix, and how to word them
1. **One dictionary family per model, and model × family confounded** (pi F7). Word it: "for Gemma Scope (Gemma 2 2B) and Gemma Scope 2 (Gemma 3 1B) JumpReLU dictionaries". Never write "SAEs lose…". The g3-vs-g2 contrast (mean vs pair-specific loss, slin share 0.9 vs 0.6) must be attributed to "model/dictionary pair", not to the model.
2. **The causal variable is a partial mediator found by one estimator.** Full write-back = 0.5-0.7 of the A/B effect in PC/OT (causal #2); val IIA 0.3-0.5 (causal #15); diffmean unusable; rank-1 DAS agrees (Spearman 0.81). Word it: "capture of the rank-8 DAS mediator (which carries 50-70 % of the task effect)". Report the mediated share next to every capture.
3. **Depth statistics rest on 6-13 effective layers**, and the tasks share one dictionary per layer. Word it: "descriptive depth profiles; dip contrast 0.27 [0.09, 0.37] across 6 task × dictionary series". No "law of depth".
4. **lin, slin and every repair are not sparse dictionaries,** and no downstream use is shown. Word it: "the repairs locate what is lost; they are not proposed as better SAEs". The skip-transcoder link (literature F7, Paulo et al.) must be cited as prior art for "an affine skip improves reconstruction".
5. **Post hoc analysis over ~438 add-on cells and many verdict rules** (statistician §2). Word it: report the pre-declared primary contrasts (lin, slin, iso, dip) with Bonferroni over those. Label everything else exploratory.
6. **The "mechanism" is reproduced by a 96-dim Gaussian toy** (round-1 F6; theorist sim4). That makes it a property of thresholded shrinkage codes, not a discovery about LMs. Word it as a strength ("predicted by a two-line model of a thresholded code"), not as an empirical surprise.
7. **Two small models (1-2B).** No wording fixes this. State it in limitations and do not extrapolate to frontier-scale SAEs.

## 5. My three reviews, rewritten for three outcomes of the box

### (a) All controls favour us
Outcome: iso ≈ 0.75·FVU and flat in the deficit; slin ≥ 2× mirror/RF; near ≫ far; titration rises.
- **R1 (soundness): 7/10.** The ladder is now a controlled measurement: the deficit-specific part of the loss is a function of near-threshold pre-activations that no map of the codes recovers. Remaining asks: per-pair hierarchical CIs; the mediated-share caveat.
- **R2 (novelty): 6/10.**
  - Still "regression dilution of a thresholded code" (toy F6, theorist M1), but now a quantitative, falsified-and-survived account. The contributions to lead with are the titration curve plus the k/d law plus the g = Φ(u) + τφ(u) formula.
  - Would go 7 with a second dictionary family (TopK) or one larger model.
- **R3: 8/10.**
- Paper shape: atlas → "attenuation of the mean + pair-specific loss at the dip" → controlled ladder (iso, mirror, RF as nulls) → threshold theory with titration as its test → limits.
- Title can say "below the threshold".

### (b) nslin/mirror or RF ≈ slin (capacity)
- **R1: 5/10.** "Sub-threshold" was a restatement of "any rich read-out of x". The dead-zone title is retracted.
- **R2: 5/10.**
- **R3: 6/10.**
- To still be an accept the paper must become **a measurement paper with a sharp negative.**
  - Claim: "the causal loss is (i) depth-specific, (ii) invisible to fidelity metrics (miner's leave-block-out table), (iii) not recoverable from x̂ or the codes by any map (clin, linxh, gains, all significantly harmful), (iv) recoverable from x through any high-capacity read-out (lin, slin, mirror, RF), (v) high-rank and isotropic with respect to the repair (k/d law)".
  - The theory section changes to: "a thresholded code is a lossy quantiser whose loss is invertible only with access to x".
  - Lead with causal's behavioural numbers (PC L15: flip capture 0.02).
  - Venue fit: an A* main-track accept is possible but borderline. A benchmark/analysis track is the safer target.

### (c) iso ≥ lin
- **R1: 4/10 unless reframed.** lin's restoration is largely "move x̂ toward x".
- **R2: 5/10.**
- **R3: 6/10.**
- The paper must drop "the information is in x" as a finding and lead with:
  - (i) the atlas and behavioural capture;
  - (ii) the shrinkage law: what is lost scales like FVU along U, and an isotropic un-shrink recovers it, which predicts capture from a label-free scalar on generic text. If iso's restoration is predictable from FVU per cell, that would finally be the label-free locator miner says the field lacks;
  - (iii) the pair-specific residual at the Gemma 3 dip (pi F2, my F4), which iso cannot remove if it is real. That becomes the "information" claim, now minimal and well controlled.
- In this world the strongest paper is "SAEs are shrinkage estimators of causal variables: a law and its exception".
- Accept chances are moderate, and the result is honest. Writer should keep a fallback title in this direction ("Right Direction, Wrong Size").

## 6. Requests (round 3)
- **pi:** commit to the verdict rules in §3 before the box runs. Add iso and the scaled-true-U per-pair corr to q2/q1b.
- **theorist:** compute the predicted capture(λ) curve for the titration from your g(u, τ) with u drawn from a plausible distribution, so the experiment has a quantitative prediction, not just "rising".
- **statistician:** put b1's two-component regression into your hierarchical framework (layer random effect). Is the FVU coefficient distinguishable from 1 and from 0 with 14 layer clusters?
- **mechanism:** measure on the box the fraction of z < 0 per latent (decides whether relu(−z) is near-affine, §2.5) and the slin density per row (needed to match densities in §3.2).
- **writer:** use the §4 wording verbatim where you agree. Prepare title variants for outcomes a/b/c now.
- **miner:** test in T04 whether d_lin − 0.75·FVU (the "specific" part) is predictable from anything label-free. If not, say so.
