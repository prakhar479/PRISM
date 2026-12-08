# Literature: novelty and positioning (agent "literature")

Scope: standard-mode WebSearch (about 14 queries) and 2 WebFetch calls, run 2026-12-08. "Fetched" = WebFetch returned page content. "Snippet" = only search-result text was seen, so details are unverified. Nothing below is cited from memory.

## 1. References found

| # | Paper (authors, year) | Source actually seen | Verification | One-line content |
|---|---|---|---|---|
| R1 | "Decomposing the Dark Matter of Sparse Autoencoders", Engels, Riggs Smith, Tegmark, TMLR 2025 | https://arxiv.org/abs/2410.14670 | FETCHED (abstract) | About half of the SAE error vector and >90% of its norm is linearly predictable from the input activation; the nonlinear remainder is "fundamentally different" and has fewer unlearned features. |
| R2 | Gurnee, "SAE reconstruction errors are (empirically) pathological", AF/LW post, Mar 2024 | https://www.alignmentforum.org/posts/rZPiuFxESMxCDHe4B/sae-reconstruction-errors-are-empir | Snippet (search text) | Swapping in an SAE reconstruction shifts next-token distributions 2.2-4.5x more (KL) than a random vector at equal distance on residual SAEs; a norm-matched control gives ~0 KL. Not peer reviewed; the mechanism is unresolved. |
| R3 | Marks, Rager, Michaud, Belinkov, Bau, Mueller, "Sparse Feature Circuits", ICLR 2025 | https://arxiv.org/abs/2403.19647 ; ICLR PDF | Snippet | Keeps SAE reconstruction error as its own nodes in attribution graphs (error nodes), so circuits are features plus error. |
| R4 | Paulo, Shabalin, Belrose, "Transcoders Beat Sparse Autoencoders for Interpretability", 2025 | https://arxiv.org/abs/2501.18823 | Snippet | Transcoders and skip-transcoders score higher on interpretability than SAEs; a linear skip path lowers reconstruction error without hurting interpretability. |
| R5 | Mueller, Geiger, Wiegreffe et al., "MIB: A Mechanistic Interpretability Benchmark", 2025 | https://arxiv.org/abs/2504.13151 | Snippet | Causal variable localization track: SAE features did not beat standard hidden-basis dimensions, while supervised methods did. |
| R6 | Geiger, Wu, Potts, Icard, Goodman, "Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations" (DAS), arXiv 2303.02536 | https://arxiv.org/abs/2303.02536 (v4) | Snippet | Gradient-learned rotation defines a causal variable subspace scored by interchange-intervention accuracy; this is the method our U comes from. |
| R7 | "Evaluating Open-Source Sparse Autoencoders on Disentangling Factual Knowledge in GPT-2 Small", 2024 | https://arxiv.org/html/2409.04478v1 | Snippet | Interchange-intervention test: four open SAEs fall short of a neuron baseline and are far from a DAS skyline. |
| R8 | Karvonen et al., "SAEBench", arXiv 2503.09532 (ICML 2025) | https://arxiv.org/abs/2503.09532v1 | Snippet | Eight-metric benchmark; gains on proxy metrics do not reliably translate to practical performance. |
| R9 | Wu et al., "AxBench", arXiv 2501.17148 (ICML 2025) | https://arxiv.org/abs/2501.17148v1 | Snippet | On steering and concept detection (Gemma-2 2B/9B), SAEs trail prompting and difference-in-means. |
| R10 | Rajamanoharan et al., "Jumping Ahead: JumpReLU SAEs", arXiv 2407.14435 | https://arxiv.org/abs/2407.14435 | Snippet | Lowering the encoder bias to cut false positives systematically underestimates feature magnitudes; JumpReLU replaces the ReLU with a thresholded activation. |
| R11 | Wright, Sharkey, "Addressing Feature Suppression in SAEs", Feb 2024 (LW/AF post) | https://www.alignmentforum.org/posts/3JuSjTZyMzaSeTxKk | Snippet; arXiv ID 2411.07853 NOT confirmed | L1 penalty suppresses active features; a per-feature scale or decoder fine-tune without sparsity reduces suppression. |
| R12 | Gao et al., "Scaling and Evaluating Sparse Autoencoders", arXiv 2406.04093 | https://arxiv.org/pdf/2406.04093 (ID appeared in search) | Title/ID only; content NOT fetched | Cited in the PAPER_PLAN for "CE does not track NMSE across layers"; this is not checked. |
| R13 | Lieberum et al., "Gemma Scope", arXiv 2408.05147 | https://arxiv.org/abs/2408.05147v2 | Snippet | JumpReLU SAEs for Gemma 2 2B, 9B and selected 27B layers. |
| R14 | McDougall et al., "Gemma Scope 2 Technical Paper", 2025 | https://huggingface.co/google/gemma-scope-2 | FETCHED (HF page); report NOT fetched | Gemma 3 at 270M, 1B, 4B, 12B, 27B (pt and it). The page does not say which sites or layers; the report is at a PDF with no arXiv ID. Per-layer fidelity numbers are NOT verified. |
| R15 | Bhalla, Srinivas, Ghandeharioun, arXiv 2411.04430 | https://arxiv.org/abs/2411.04430 | Snippet | Intervention-based metrics for SAEs; mislabeled features can undermine causal claims. |

Could not verify (do not cite as checked):
- arXiv 2503.17272 "KL fine-tuning of SAEs" (Karvonen et al., per PAPER_PLAN). Searches returned nothing for this ID. The ID that does exist for SAEBench is 2503.09532. The PAPER_PLAN reference looks wrong; fix before submission.
- Korznikov et al. "sanity checks: random decoders" (named in PAPER_PLAN). Not searched.
- A 2026 ACL paper (aclanthology 2026.acl-long.782) and a NeurIPS 2026 "Same Label, Different Feature" paper. Seen only as titles or links; content not read.
- A July 2026 "causal inertness" audit (77% of recovered features inert): a single blog-level result. Not used.
- No 2024-2026 paper found that measures causal-subspace (DAS) capture of SAE reconstructions across all layers. Risk (ii) in PAPER_PLAN is not closed; the search only shows the closest work (R5, R7, the 2026 ACL framing).

## 2. Claim-by-claim positioning

**C1 (capture of a DAS subspace by SAE features, 0.4-1.0).** Partly known in spirit: R7 and R5 show SAEs underperform DAS and neuron baselines on causal tasks; R6 is our DAS source. The per-depth capture and the feature-only gap along U appear new in the searches. Cite R5, R7, R6.

**C2 (fidelity metrics do not predict capture across depth).** Known in general form: R8 (proxy metrics do not transfer) and R12 (CE vs NMSE mismatch, unchecked). The depth-specific, causal-capture version looks new. Position as an instance of the proxy-vs-task gap in R8.

**C3 (lost causal information is linearly present in x; codes and reconstruction do not repair it).** Largest overlap. R1 already shows the error is about half linearly predictable from x (>90% of norm). Our new parts are: (a) the predictor is scored on a causal variable, not on the error; (b) random-map null (rlin) and code/reconstruction-based ridge; (c) high-rank requirement. Positioning: "R1's linear part carries the causal information." Careful: R1 says the *nonlinear* part is the one with fewer unlearned features, which is related to our sub-threshold hypothesis (C18), so the two may conflict or overlap.

**C4 (deficit is generic, not task-specific; placebo and random subspaces).** Not a literature claim. Gurnee's norm-matched control (R2) is a precedent for placebo-style controls.

**C5 (wrong direction, right length).** Gurnee (R2) supports direction over norm for next-token KL. Shrinkage literature (R10, R11) says magnitude is systematically underestimated, which is the opposite emphasis. Our length-ratio ~1 result on the whole difference runs against R10's magnitude-shrinkage story; cite both and say which is observed.

**C6 (no post-hoc gain restores capture).** No direct precedent found. R11 (per-feature scale fine-tune) is the closest "scale" repair, and it reports modest gains on reconstruction, not causal capture.

**C7 (ridge on x repairs causal information; random map and code maps do not).** R1 gives the linear-predictability precedent. The rlin and code-map controls are our contribution. Hostile reading: a full-rank linear copy of x is simply a linear skip path, which R4 and R3 (error nodes, skip transcoders) already use. The novelty is the measurement that this skip restores *causal* state, not the architecture.

**C8 (missing information is high-rank).** Not in the searched literature. R1 reports that linear predictability is "about half of the vector" but gives no rank analysis as far as the abstract shows.

**C9 (KL+MSE fine-tuning helps a little).** Cannot position: the cited Karvonen KL-FT reference is unverified (see above). Gao (R12) and SAEBench (R8) are the candidates for the KL-fine-tuning precedent; check before writing.

**C10 (local-difference loss hurts).** No precedent found. Keep as a negative result.

**C11 (SAE error vs equal-norm noise: 0.16-1.03x on Gemma 3, 1.9-5.4x on Gemma 2).** Not new as a method. R2 already compares SAE reconstruction error with an equal-distance random vector and a norm-matched control. Our result is a replication on two models with a corrected protocol (cross-entropy on generic text). It must cite R2 explicitly and state that R2 found 2.2-4.5x on residual streams, while our Gemma 3 value is below 1 (a conflict to explain, not hide).

**C12 (switching of latents carries most of the difference; thresholds explain part of the missing gain).** R10 already argues the threshold causes magnitude errors. The "switch-dominated" split is our decomposition; cite R10.

**C13 (mid-depth drop is not specific to SAEs; PCA shows it).** No precedent found.

**C14, C15, C16.** REFUTED or closed internally; no literature check needed beyond the notes above.

**C17 (along U: aligned but attenuated; gamma_U tracks capture).** Shrinkage (R10, R11) predicts attenuation. Alignment-with-attenuation along a causal subspace is a new framing, but the phenomenon is known. Position as the causal-subspace version of known shrinkage.

**C18 (lost information is sub-threshold).** Related to R1's nonlinear-error and R10's threshold argument. Not claimed yet; keep it as a hypothesis.

## 3. New vs known (summary)

- Known, must cite: linear predictability of SAE error from x (R1); equal-distance and norm-matched controls showing direction matters (R2); magnitude shrinkage and threshold bias (R10, R11); skip / error-node architectures as the fix (R3, R4); SAEs lag DAS and neuron baselines on causal tasks (R5, R7); proxy metrics fail to track task performance (R8, R9).
- Likely new: per-depth causal capture of a DAS subspace by SAE features (C1, C2); the random-map and code-map ladder that locates the causal information in x (C3, C7); high-rank requirement (C8); the along-U attenuation framing (C17).
- Unclear: KL fine-tuning (C9) until its reference is verified; C10.

## 4. What a hostile reviewer will say

1. "Engels et al. (R1) already show the error is linearly predictable from x. Your ridge on x is their predictor, applied to a DAS subspace. Show what the causal part adds beyond R1." Our answer must be the rlin null, code-map failure and high-rank result.
2. "A linear skip repairs anything; this is architecture, not a discovery." R3 and R4 already use this. Position the result as a diagnosis of which input carries the causal state, not a new architecture.
3. "Gurnee (R2) already did the random-vector control on the same KL measure. Your C11 is a replication with a different metric, and your Gemma 3 numbers go the other way." Explain the metric and model difference; cite R2 prominently.
4. "Shrinkage is known (R10, R11). Attenuation along U is not a finding." Require the oracle-scaling test (batch 6) before claiming more than known shrinkage.
5. "Your depth and task claims rest on 2 models and 3-4 tasks, and the KL-FT citation is wrong." Fix the reference, and state the effective n (about n/3 per depth profile).
6. "MIB (R5) and 2409.04478 (R7) already find SAEs fail causal variable tests; what is new about yours?" Answer: per-depth capture and the lost-information location, not the basic failure.

## 5. Actions before submission (not done here, repo not edited)

- Fix or remove the arXiv 2503.17272 reference in docs/PAPER_PLAN.md; SAEBench is 2503.09532.
- Fetch R12 (Gao et al.), R10 (JumpReLU) and the Gemma Scope 2 technical report before citing their content.
- Add R1, R2, R5, R7 to the PAPER_PLAN related-work list with the positioning above.
- Re-run the 2026 search with more specific terms (causal subspace, DAS, SAE error) before the Jan deadline; risk (ii) is still open.
