# The story of this project, start to finish (final, 2026-12-10)

*A readable account of what we asked, what we ran, what we found, what we got wrong, and what the paper can claim. Numbers are the audited ones; row-by-row evidence is in `FINDINGS_CATALOGUE.md`, claim grades in `CLAIMS_LEDGER.md`, figures in `paper_artifacts/figures/`, provenance in `paper_artifacts/PROVENANCE.md`.*

---

## 0. The whole thing in one page

**The question.** Interpretability researchers replace a language model's internal state with the reconstruction of a *sparse autoencoder* (SAE, a "dictionary" of features) and then reason about the features. Do the features still carry the variable the model actually uses to do a task? We measure this causally, layer by layer, on two models (Gemma 2 2B, Gemma 3 1B), three tasks (people-cities, object tracking, indirect-object / IOI) plus running sum and refusal.

**What we found, in order.**
1. **The features keep most of the causal variable, but not all, and how much depends on depth.** On Gemma 3 capture falls from ~1.0 at the first layers to 0.4–0.6 in the middle (layers 11–15) and recovers to 0.8–0.9; on Gemma 2 it declines gradually toward the last layers and depends more on the task. (Figs 1–3)
2. **The usual fidelity numbers (variance unexplained, cross-entropy, error size) do not tell you where this happens.** Within a layer they rank dictionaries sensibly; across depth none beats chance at our sample size. (Fig 15)
3. **What is lost is spread across almost every example, is not special to the answer, and lives in latents that switch on and off.** (Figs 4, 12, 16)
4. **The lost causal information is still in the residual stream, and a *label-free* linear map fitted on ordinary text gets it back.** A ridge of the SAE error on the input x restores capture by 0.12–0.52 in 54 cells on both models, several dictionaries, and refusal. A random map of the same size, the same map applied to *another* token's x, and any map built from the codes or from the reconstruction do not. (Figs 8, 17)
5. **The recoverable part is the part the JumpReLU threshold throws away.** A ridge on *only* the sub-threshold positive pre-activations — exactly what the dictionary zeroes — repairs as much as the full ridge on x (Gemma 3: 0.14–0.52 vs 0.25–0.52; Gemma 2: about half to two-thirds of it in capture, all of it in cross-entropy). It is **high-rank**: a rank-256 truncation recovers only 10–35 % of the gain. (Figs 11, 17, 18, 20)
6. **Along the task's causal subspace the dictionary's reconstruction is an aligned but shrunken copy, and the shrink factor is exactly the capture.** Scaling the reconstructed component by 1/capture restores capture to 1 (r = 0.95 over 30 cells, median ratio 0.98–1.01), even for object tracking at its deepest dip, where the shrink factor is 2.5. (Figs 6, 7, 19, 22)
7. **Nothing cheap fixes it:** no label-free low-rank subspace, no scalar/per-axis/matrix gain fitted on text, KL fine-tuning only a little, our "difference-aware" training loss makes things worse. (Fig 13)

**One sentence for the paper.** *Sparse dictionaries lose a depth-dependent share of a task's causal information; what they lose is attenuated along the causal subspace, is high-rank, sits below the JumpReLU thresholds, is still linearly present in the input, and cannot be recovered from anything the dictionary itself keeps.*

---

## 1. Plain-language setting

- **Residual stream (x).** The vector a transformer layer passes on. Everything the model computes later is a function of it.
- **Sparse autoencoder / dictionary.** A tool that rewrites x as a sparse sum of "features": x ≈ x̂ = Σ f_i · d_i. We use Gemma Scope (Gemma 2) and Gemma Scope 2 (Gemma 3) dictionaries (16k–262k features, small/big average number of active features "L0"). They are **JumpReLU** SAEs: a feature is on only when its pre-activation z exceeds a per-feature threshold; below the threshold it is exactly zero (the "dead zone").
- **Error.** ε = x − x̂, everything the dictionary does not reproduce. Using only x̂ in place of x is "the features-only world".
- **Causal variable and DAS.** For each task we look for the low-dimensional subspace U (8 dimensions) of x that *causes* the model's answer to change when swapped between two minimal-pair prompts A and B (distributed alignment search, DAS; kl objective, 3 independent seeds, held-out validity gate, random-subspace nulls). *full write-back*: put A's U-component into B's run. *features-only write-back*: put in only the dictionary's reconstruction of that component.
- **Capture** = effect of the features-only write-back ÷ effect of the full write-back (1 = the dictionary keeps everything the model uses along U; it can exceed 1 when the reconstructed write-back moves the output more than the true one). **Gap** = how much task behaviour is lost when only x̂ is copied from the clean run.
- **Add-ons ("repairs").** Corrections added to x̂, always fitted on generic web text (pile10k) with no task labels. *lin* = ridge regression of the error on x. Controls: *rlin* (random map, same Frobenius norm), *plin* (lin's map applied to a *different* token's x), *linxh* (ridge on the reconstruction x̂), *clin* (ridge on the active codes), *slin* (ridge on the sub-threshold pre-activations only), *linr_k* (lin truncated to rank k), *gain / dgain / mgain* (scalar / per-axis / matrix gain of x̂), *var/fis/sens/wsens/rnd_k* (k-dimensional error subspaces; o-prefixed = oracle).
- **Tasks.** People-cities (which city does a person live in), object tracking (which box holds an object, no-default design), IOI, running sum (Gemma 2 only; Gemma 3 1B is at chance), refusal (Gemma 3 1B-IT, harmful vs harmless prompts).

---

## 2. The journey, chapter by chapter

### Chapter 1 — Does the dictionary keep what the model uses? (the atlas)

*Early work (PRISM, breadth pilot, g3 pilot).* On Gemma 2 2B the features carried most of three task variables (capture 0.55–0.96), the missing part was small in decisions but large in logits, wider dictionaries raised capture but did not close the gap, and error directions chosen by output *gradient* (a task-label oracle) repaired a lot while error PCA did not. Binding ("relations are the blind spot") and magnitude ("numbers hide in the error") — our two original headline hypotheses — were **refuted** (P1, P5). A KL-fine-tuned dictionary cut held-out CE by ~27 % (PD). Across dictionary families on Gemma 3 (P12) capture tracked reconstruction error (rho −0.80) and crosscoders were worst; refusal on Gemma 3 1B-IT was mostly in the features (P13). Capability checks: Gemma 3 1B is at chance on the running sum, solves object tracking 62–70 %, IOI 100 %.

*The atlas (P20, P22, P28, P21, P25).* Every layer of Gemma 3 (small and big L0, 156 cells, 3 seeds), the refusal direction, a width × L0 grid, and Gemma 2 (every even layer, 16k/65k).
- **Gemma 3:** capture ≥ 0.9 at layers 0–7, then falls to **0.37–0.60 at layers 13–15** in all three tasks (21–35× the seed sd), recovers to 0.8–0.9. The dip location is stable (normalised depth 0.52–0.60).
- **Gemma 2:** no common mid dip. Running sum, IOI and people-cities decline to their minima at layers 20–24 (0.58–0.78); object tracking has its own mid dip (0.75 at L14). Layer explains 47 % of capture variance, task 21 % (Gemma 3: 57 % / 6 %).
- More L0 and more width both help (≈ +0.09 and +0.04–0.07); "sparsity beats width" is *not* established. 
*(Fig 1, 2, 3; S16–S20′, S35, S38, S45, S51)*

### Chapter 2 — Can the standard numbers tell us? (fidelity vs faithfulness)

Fraction of variance unexplained, held-out CE delta, relative error, the SAEBench-style splice-vs-noise cost: within a layer they order the width × L0 grid (relative error rho −0.86). Across depth none predicts capture: the intervals span zero at our effective sample size (6–13 independent layers), so the honest statement is "underpowered, not shown null". The new, label-free **generic difference gain** (how well the reconstruction carries the difference between two nearly identical texts) falls smoothly with depth while capture dips and recovers: it does not predict either.

*Noise protocol (and an error we fixed).* A ratio we had reported ("the SAE error is less harmful than random noise") was mislabelled. Corrected: on **Gemma 2 the error is 1.9–5.4× worse than norm-matched noise** (Gurnee's sign); on **Gemma 3 it is 0.16–1.03×**; and the same error attached to the *wrong token* costs ≈ 2× the real error — the error is token-specific and benign on its own token. *(Figs 14, 15; S5′, S18′, S27, S30)*

### Chapter 3 — What exactly is lost? (characterisation)

- **Generic, not answer-specific.** The gain of the reconstructed *difference* on placebo pairs (a different person's city changes, the answer does not) and on random 8-d subspaces is the same as on the real pairs at 8 of 13 layers. *(Fig 16)*
- **Diffuse across pairs.** At the Gemma 3 dip the median pair keeps 33–50 % of the subspace effect, only 0–16 % of pairs keep ≥ 70 % (95–99 % at layer 3), the worst 20 % of pairs carry only 30–40 % of the shortfall. *(Fig 4)*
- **Right length, wrong direction (whole difference); aligned but short (along U).** The whole reconstructed difference has about the right length (ratio 0.85–1.1) but its cosine with the truth falls to 0.55–0.7 at depth; inside the 8-d causal subspace the picture is reversed: cosine 0.85–1.0, length 0.3–0.9. The energy of a difference sits mostly outside U, which is why whole-difference statistics mislead. *(Figs 5, 6)*
- **Switching latents carry the difference.** 83–100 % of the reconstructed difference comes from latents that switch on/off; latents active on both sides contribute 1–12 %. Removing the thresholds overshoots on Gemma 3 and recovers 0.7 of the missing gain on Gemma 2. *(Fig 12)*
- **Object tracking on the answer token.** The span-wide statistics are ~90 % context rows, so object tracking looked "perfect" (gain ≈ cosine ≈ 1) while capture dipped to 0.37. On the **answer token** the gain and cosine fall to 0.31 / 0.43 at the dip and track capture (Spearman 0.77–0.83 in all three tasks, final box). *(Figs 7, 22)*
- **Causal directions are only weakly sparse.** Five decoder atoms explain 10–40 % of a DAS direction (random: 6 %); lowest at the Gemma 3 dip layers; weak correlation with capture (0.35–0.59). *(S44)*
- **Low-rank PCA is not a substitute** (rank-256 reproduces a mid-depth drop, never the late recovery; not fidelity-matched). *(S28, S36)*

### Chapter 4 — Can it be repaired without labels? (mostly no)

- **Label-free low-rank subspaces** (variance, Fisher, sensitivity, random draws, k = 2–32): closure 0.00–0.06, inside the random null; even the *oracle* projection of the true error on the top-k variance directions closes only 0.00–0.07 at k = 32 and ~0.1–0.9 at k = 512; exactly 1.000 at k = d (sanity cell passes in all cells). The causal error is **high-rank**. *(R9, S32; Fig 11)*
- **Gains** (scalar, per-axis, matrix, fitted on cross-document differences): ≈ 0 effect, CE unchanged; the fitted gains were ≈ 1. Narrow negative (they were never fitted on small local differences), but length ≈ 1 explains why. *(R10, S25)*
- **Training.** KL+MSE fine-tuning: CE −27 %, capture +0.02…+0.05 (+0.22 at one late people-cities cell where the gap halves); MSE-only: no change; our difference-aware loss: **worse** (lower capture, higher CE, sparser dictionaries) and it was not even optimising its own target. *(S33, S34, S46, S50; Fig 13)*

### Chapter 5 — Where is the lost information? (the information ladder)

*Batch 5 (P50–P54) then the final box (P62–P63), 54 + 15 cells.* The idea: if the lost information is *information* and not a calibration error, then a repair that reads the right input should restore capture and one that reads the dictionary's own outputs should not.

| repair (all fitted on generic text) | reads | change in capture |
|---|---|---|
| **lin** | x | **+0.12…+0.52** (Gemma 3), +0.05…+0.45 (Gemma 2); also lowers CE (0.23 → 0.15) and FVU (0.20 → 0.12) |
| rlin (random map, same norm) | – | ≈ 0 (CE gets worse: +1.1) |
| plin (lin's map on another token's x) | x of another row | ≈ 0 (≤ 0.05); CE worse |
| linxh | the reconstruction | −0.03…−0.15 |
| clin | the active codes | −0.02…−0.20 |
| **slin** | **only the sub-threshold positive pre-activations** | **+0.14…+0.52 (Gemma 3), +0.09…+0.19 (Gemma 2)**; CE 0.228 → 0.122 (better than lin) |
| lin, rank 4 / 16 / 64 / 256 | x, truncated | 0.01 / 0.02 / 0.04 / 0.14 (median) |
Verdicts per cell: "information in x" (X) in 50 of 58 batch-5 cells (the 8 others are shallow layers or tiny gaps); in the final box the sub-threshold rung (Z) holds in 8 of 9 Gemma 3 and 4 of 6 Gemma 2 cells. Pair-bootstrap intervals put 46 of 54 lin cells wholly above +0.15 and all 54 above 0; clin and linxh are significantly *negative*. Per nat of CE recovered, lin gains ≈ 4.4 capture, KL fine-tuning 0.3–2: it is not "just a better reconstruction". The gain is proportional to the deficit (cap_after = 0.61 + 0.56 · cap_before) and a denser dictionary needs less. *(Figs 8–11, 17, 18, 20; S40, S41, S47)*

Two caveats we state ourselves: `lin` is a linear skip, i.e. it reads x, so it is not an SAE any more (the point is *where the information is*, not a new architecture); and on Gemma 2 slin recovers about half to two-thirds of lin's capture gain (all of its CE gain), so "the dead zone" is the main but not the only carrier there.

### Chapter 6 — Why does capture dip? Attenuation along the causal subspace

*Final box (P60, P61).* If the reconstructed U-component is a faithfully-aligned but shrunken copy, then scaling it by the right factor should restore capture. We scaled it by 1.25 / 1.5 / 2 / 3 (an oracle: no new dictionary).
- Capture rises almost linearly with the scale; the scale s* at which capture reaches 1 equals 1/capture (correlation 0.95 / 0.94, median ratio 0.98 / 1.01) in 30 cells of both models, all three tasks.
- Gemma 3: s* ranges from 1.2 at the clean layers to **2.5 at the layer-15 dip** (object tracking, people-cities), 1.4–2.6 for IOI. Gemma 2: 1.1–1.8.
- A fixed, label-free gain cannot do this: the shrink factor is specific to the task subspace and depth; a scalar fitted on text is ≈ 1.
- Estimator check: rank-1 DAS reproduces the rank-8 captures (Spearman 0.8, mean |difference| 0.10); the difference of means does not (0.1–0.4, negative where the full effect is small) — so capture is stated for DAS.
*(Figs 19, 21, 22; S43, S48; final box)*

Putting chapters 3, 5 and 6 together: at mid depth the sparse code carries a small difference through a handful of switching latents and drops the sub-threshold component; along the task subspace what survives is the right direction at 1/s* of the size; reading x (or only the dead zone) restores it.

### Chapter 7 — Wrong turns, retractions and audit corrections (kept honest)

| what we believed | what happened |
|---|---|
| Binding and magnitude are SAE blind spots | refuted (P1, P5) |
| "SAE error is less harmful than noise" | mislabelled ratio; opposite sign on Gemma 2, 0.16–1.03× on Gemma 3 |
| "Dark matter has a direction" (a label-free k-dim subspace repairs) | refuted twice (R9) |
| "The dip is a gain deficit — the reconstruction is too short" | wrong for the whole difference (length ≈ 1); right *along U* (final box) |
| A scalar gain fixes it | no; gains fitted on text are ≈ 1 (R10) |
| zlin (ridge on all pre-activations) tests the sub-threshold hypothesis | void: z is affine in x, so zlin = lin; replaced by slin |
| threshold-scaled decodes test the dead zone | invalid reconstructions (CE +7 nats at L13) |
| Difference-aware training loss helps | worse; weight scaled with depth; not optimising its target (R11) |
| Mid-depth dip on both models; "depth, not task" | Gemma 3 only; Gemma 2 declines late and depends more on the task |
| Placebo within 0.07 at 11/13 layers | 8/13 |
| Capture is in [0, 1] | reaches 1.27 (overshoot) |
| rlin is a clean null | it ruins the reconstruction; plin and the rank curve added |
| zlin / thr sub-threshold verdicts "Z in 47 of 58" | artefact of the flawed rung; retracted |
| KL-fine-tune reference "arXiv 2503.17272" | unverified; removed |
Eight independent audit agents (statistics, cross-batch consistency, mechanism, ladder, depth, negative results, literature, reviewer) found the number problems above; their reports are in `paper_artifacts/audit/`.

---

## 3. Hypothesis ledger (every hypothesis we tested)

| # | hypothesis | verdict | where |
|---|---|---|---|
| H1 | features keep most of a causal variable | **supported** (0.4–1.0, depth-dependent) | atlas |
| H2 | capture dips at mid depth | **Gemma 3 yes; Gemma 2 no common dip** | P20, P21 |
| H3 | standard fidelity metrics predict where depth hurts | **not shown** (underpowered); within-layer yes | S18′, S27 |
| H4 | binding is a blind spot | refuted | P1 |
| H5 | magnitude goes dark | refuted | P5 |
| H6 | a label-free sensitivity subspace repairs the gap | refuted | P23–P26, P34, P36 |
| H7 | the missing part is a decoder problem (a map of the codes repairs it) | refuted | P27 clin/cmlp |
| H8 | the missing part is information absent from the codes but present in x | **supported** | P27, P50–P54, P62–P63 |
| H9 | the lin effect is mechanical (any x-linear injection helps) | refuted | rlin, plin |
| H10 | the repair is low-rank | refuted (rank 256 < ⅓) | linr, oracle curve |
| H11 | the lost information is the sub-threshold part | **supported** (Gemma 3 fully; Gemma 2 about half to two-thirds of capture) | slin |
| H12 | the deficit is a too-short reconstruction (gain) | wrong for the whole difference; **right along U** | G9, G11 |
| H13 | a scalar/per-axis/matrix gain fitted on text fixes it | refuted | R10 |
| H14 | the deficit is specific to answer-relevant differences | refuted (placebo, random subspaces) | S24 (8/13) |
| H15 | the deficit is concentrated in a few pairs | refuted (diffuse) | S39 |
| H16 | object tracking's dip is not linear attenuation | refuted: it is attenuation on the answer token | S48, final box |
| H17 | PCA at equal rank reproduces the dictionary's pattern | partly (drop yes, recovery no) | S28, S36 |
| H18 | KL fine-tuning fixes it | small effect | S33, S46 |
| H19 | a difference-aware loss fixes it | refuted | R11 |
| H20 | capture is an artefact of the DAS estimator | rank-1 DAS agrees; difference of means invalid | G12 |
| H21 | the error is less harmful than noise | model-dependent (Gemma 2 worse, Gemma 3 less); token-specific | S30 |

---

## 4. Experiment index

| id | what | model | key result |
|---|---|---|---|
| PRISM R1–R5 | audit of capture, error directions, width, resampled errors | Gemma 2 2B | features carry most; flip gap 0.147; width helps not closes |
| P0 | protocol check (objective × seed) | Gemma 2 | capture moves 0.06–0.13 → protocol rules |
| P1, P5 | binding, magnitude | Gemma 2 | refuted |
| P7 | gradient-chosen error directions | Gemma 2 | repairs (task-label oracle) |
| P8, P11, P12, P13 | Gemma 3 replicate, OT-v2, dictionary families, refusal | Gemma 3 | capture tracks error; crosscoders worst; refusal in features |
| PD | KL+MSE fine-tune | Gemma 2 | CE −27 % |
| E23 | noise protocol | Gemma 2 | corrected: error 2–5× noise |
| P20, P22, P28 | depth atlas, refusal atlas, width × L0 | Gemma 3 | mid-depth dip |
| P21 | depth atlas | Gemma 2 | late decline, no common mid dip |
| P23–P26 | label-free subspace repair | Gemma 2 / 3 | no (H6) |
| P30, P35 | position-resolved capture, gain at all layers, gain probes | Gemma 3 | gain tracks capture; gains don't help |
| P31, P32, P33 | gain add-ons, placebo, PCA baseline | Gemma 3 | no gain effect; generic deficit; PCA drop |
| P27, P34, P36 | decoder vs information, oracle k-curve, lin | Gemma 2 / 3 | information in x; high-rank |
| P40 (+24 fine-tunes) | KL / MSE / difference loss | Gemma 2 | KL small; diff loss worse |
| P42, P44 | gain atlas, placebo | Gemma 2 | along-U gain tracks capture |
| P50–P54 | information ladder (3 dictionaries, 2 models, refusal) | both | lin yes; rlin / linxh / clin no |
| P60, P61 | oracle scaling, estimators | Gemma 3 / 2 | s* = 1/capture; DAS-1 agrees, diffmean fails |
| P62, P63 | lin + plin / rlin / rank / slin in one run | Gemma 3 / 2 | plin no; high rank; slin ≈ lin |

---

## 5. What the paper can claim (final grades)

**Strong.** (1) The atlas: capture by depth, task, model, dictionary (two patterns). (2) The ladder: information is in x, and in particular in the sub-threshold part of the encoder's pre-activations — not in the codes, not in the reconstruction, not mechanical (rlin, plin ≈ 0; lin ≫ KL fine-tuning per nat of CE). (3) The repair is high-rank. (4) Along U the dictionary's component is an aligned, shrunken copy with shrink factor 1/capture. (5) Label-free subspaces, gains, our difference loss do not repair; KL fine-tuning only a little.
**Qualified.** Fidelity metrics (underpowered); the Gemma 3 depth pattern (one dictionary family per model); the answer-token mechanism (Gemma 3; on Gemma 2 the whole-span gain already tracks capture); slin on Gemma 2 (≈ half to two-thirds in capture); noise protocol (generic-text CE); PCA control (not fidelity-matched).
**Not claimed.** That an SAE "is" a linear skip; that the dead zone is the *only* carrier; any claim from the difference-of-means estimator; "sparsity beats width"; "depth, not task" outside Gemma 3.
**Limits to state.** Two small models, one dictionary family per model, three tasks, DAS (and rank-1 DAS) for the causal variable, n ≈ 150 pairs per cell, effective sample sizes for depth statistics 6–13, `lin`/`slin` are not sparse dictionaries.

## 6. How the paper is organised (figures)

1. The atlas (Figs 1–3, 21) → 2. fidelity is not faithfulness (Figs 14, 15) → 3. what is lost (Figs 4–7, 12, 16, 22) → 4. what does not repair it (Figs 11, 13) → 5. the information ladder (Figs 8–10, 17, 18, 20) → 6. attenuation (Fig 19) → limits. Title direction: *"The Codes Forget What x Still Knows: Causal Information Lost by Sparse Dictionaries Sits Below the Threshold, in High Rank"* — fallback (atlas + negatives) no longer needed. Schedule: data frozen now; figures freeze 5 Jan; abstract 14 Jan; paper 22 Jan.

## 7. Open items (writing, not experiments)

Verify every reference before citing (Engels et al. 2410.14670 is the closest prior; Gurnee's post; skip-transcoders 2501.18823; MIB 2504.13151; remove the unverified KL-fine-tune reference); re-search for 2025–26 causal-subspace-capture work; decide whether to add a random-latent-subset control for slin as a one-line limitation; refresh the anonymised `release` branch from the frozen results; clean-checkout reproduction of all analysis scripts and the full test suite.
