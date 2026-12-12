# Review r9 (round 3, fresh reader): "Sparse Autoencoders Shrink Small Causal Steps"

## Summary
The paper defines "capture": the answer-logit effect of patching the SAE reconstruction's difference along a rank-8 DAS subspace U, divided by the effect of patching the true residual difference. It measures capture on Gemma 2 2B (Gemma Scope) and Gemma 3 1B (Gemma Scope 2) over 252 layer x task x dictionary cells. Findings:
- Capture is far below 1 at mid-depth on Gemma 3 (0.37-0.39 at layer 15).
- Capture rises with step size p (about 0.5-0.6 at p=1/4, 0.86-0.90 at p=2).
- A label-free ridge from x to the SAE error (lin) raises capture by +0.29. The same ridge on codes or on x-hat lowers it.
- The repair is nearly isotropic: a scalar re-insertion of x matches lin, and the dead-zone bands are not specific.
- Standard fidelity statistics did not predict capture, though the test is underpowered.
- A regression-dilution heuristic is offered.

The abstract and Sec. 9 are candid about the failed pre-registered controls and the post hoc restriction to p <= 2.

## Strengths
- Honest reporting. Failed pre-registrations are stated (Sec. 5, Sec. 9(iv)), the scope disclaimers are explicit, and the paper does not claim the dead zone as the cause.
- A causal, intervention-based quantity that complements FVU/CE (Sec. 3), with a large atlas (252 cells), seed and bootstrap floors (App. B), and layer-cluster intervals.
- Useful controls: random and wrong-row maps, and the contrast between lin and clin/linxh (Sec. 5). The scalar-ridge versus tr(W)/d result is a clear, falsifiable observation.
- The step-size titration (Fig. 3, Table 3) is an original angle, and the response-saturation caveat is acknowledged.
- Practical message: report step-size-resolved causal checks next to FVU and CE (Sec. 9).

## Weaknesses

**Soundness**
1. The headline mechanism is not identified. The paper says a "compressive readout would give a similar curve" (Sec. 4, Intro item 4), and the Gaussian toy does not reproduce the effect size (App. K). So "size dependence" is established, but "thresholded codes" is not. The title claim, "SAEs shrink small causal steps", is close to a restatement of capture < 1 plus a monotone dose-response.
2. The step-size result is partly post hoc. The registered p=1/4 vs p=4 comparison was uninterpretable, and the p <= 2 analysis was chosen afterwards. The "flat at clean layers" half of the registered rule failed (Sec. 4). At p=2 the input is off-distribution for the SAE. Natural step variation gives only +0.03 [-0.01, 0.08]. This is the paper's headline and its evidence is the weakest part.
3. The ratio metric is fragile. The denominator is the true effect, which is nonmonotone in p (Sec. 4: it explodes at layers 17 and 22). U mediates only 0.5-0.7 of the effect. U comes from DAS, which has known illusion issues (Makelov et al., 2024), and seeds differ by cosine 0.26-0.6. Capture is then reported as seed-invariant to within 0.018. That is surprising, and it suggests capture is a generic property of the layer rather than of U. The placebo result (Sec. 3: placebo gain = real gain) confirms this. It undercuts the framing that this is about the task's causal variable.
4. Statistics. About 380 post hoc fits are analysed. Only 1-2 of the pre-registered controls passed. The "no fidelity statistic predicts capture" claim rests on 6-13 effective layers, so it is a non-finding presented in the abstract as "fidelity scores did not locate it". The paper then calls lin's gain "loaded on both FVU and deficit", which is not separable from an isotropic scalar (Sec. 5, last paragraph).
5. Confounds. Model, dictionary recipe and L0 are fully confounded (Gemma 2 vs 3). There is one dictionary family per model, no TopK/Gated SAE, and the dip may be a Gemma Scope 2 training artefact. The generalisation to "SAEs" in the title is not supported.
6. Interpretive circularity. lin re-inserts x, so it restores capture by construction (acknowledged in Sec. 1 "Scope"). The positive contrasts therefore reduce to "skip connections help", which is expected (the paper says so in Sec. 8). The remaining content is the negative results (codes/x-hat ridges hurt), which also follows from x-hat ~ E[x|codes].

**Novelty.** Engels et al. (2025) already show that SAE error is linearly predictable from x. Wright & Sharkey and Gurnee cover shrinkage and dilution. The new elements are the step-size dependence and the causal-subspace framing. Both are modest, and their mechanism is unresolved.

**Significance.** No downstream benefit is shown: no circuit-faithfulness change, no comparison against an affine skip or transcoder baseline. The "recoverable from x but not from the sparse code" claim is neither surprising nor actionable. Two small models are tested. The practical recommendation (report step-size-resolved checks) is plausible but not shown to change any conclusion in a real circuit study.

**Clarity.** The text is extremely dense, with about 20 readout names (lin, isot, iso, slin, plin, clin, linxh, rlin ...) and many bracketed intervals per paragraph. The main text is the hardest part to follow, and the 30 pages with about 45 appendix tables read as a lab log. Fig. 4 and Table 4 give multiple overlapping normalisations (share of gain vs raw capture). Sec. 5 mixes pre-registered and post hoc results without visual marking. The rank-law exponent beta and its relation to the theory are hard to follow. Fig. 3 grey lines are unreadable. Several numbers (e.g. "+0.29", "54 cells", "58 cells") use varying denominators.

## Questions for authors
1. Does a plain affine skip or transcoder-style baseline (trained, not ridge) give the same capture, and does it change any real circuit conclusion (e.g. IOI circuit faithfulness)?
2. Do TopK, Gated or Matryoshka dictionaries at matched L0 show the same step-size curve? A matched-L0 Gemma 2 dictionary would break the model/L0 confound.
3. Can you discriminate threshold from other compressive readouts, for example by replacing JumpReLU with a threshold-free reconstruction of the same codes, or by using a synthetic SAE with a known ground truth?
4. Since placebo capture equals real capture, why is U (rather than any random rank-8 subspace) needed? What is capture on random subspaces?
5. How does capture depend on token position beyond the answer row, and on prompt templates (task variety is 3-4 tasks)?
6. Why is p=2 not outside the SAE training distribution to a degree that matters? Is a norm-matched control available?

## Limitations adequacy
Good on the paper's own claims: Sec. 9 is thorough and honest about confounds, the post hoc status and underpowered tests. It is inadequate on one point. The abstract and title still lead with a mechanism-flavoured and general claim ("SAEs shrink") that the limitations then retract.

## Score
**3 (weak reject / borderline-)**, on a 1-6 scale. Confidence 4/5.

The measurement is careful and the honesty is rare. But the main positive finding is partly tautological, the mechanism is unidentified, the step-size evidence is post hoc, the scope is two models with two confounded dictionary families, and the writing is hard to digest. A tighter paper that claims only "capture is a dose-dependent, depth-dependent quantity that FVU misses" would be borderline-accept at best.

## Eight changes that would most raise my score

**Text-only**
1. Retitle and rewrite the abstract around what is established (capture is depth- and size-dependent; a skip-like scalar restores it). Drop "shrink" as a mechanism word, or add "for JumpReLU dictionaries in two Gemma models".
2. Cut the main text to 4-5 readouts (dict, lin, isot, clin/linxh, random). Move the rest to the appendix and add a one-line glossary table. Mark pre-registered vs post hoc results in every table and figure caption.
3. Make Fig. 3 readable (show only the means and bands per cluster). State the number of cells and the denominator in every headline number.

**Existing data**
4. Report random-rank-8 subspace capture next to DAS capture on all atlas cells, to settle whether capture depends on U at all (placebo result, Sec. 3). Report the unrestricted p-range with the response-saturation cells masked, instead of the post hoc p <= 2 cut.
5. Report whether the Gemma 3 dip aligns with the dictionary statistics you already have (dead-zone counts per token, threshold magnitudes) in a pre-specified, depth-detrended way. Otherwise remove the dead-zone language from the main text.

**New compute**
6. Add one dictionary of another type (TopK or BatchTopK, ideally with matched L0 on the same model) and test whether the step-size curve and the dip persist. This is the highest-value experiment, because it addresses the model/recipe/L0 confound and the "SAEs" in the title.
7. Add a trained affine-skip baseline (skip transcoder or an SAE with a learned linear skip) and show capture plus one real downstream use, such as IOI or object-tracking circuit faithfulness or steering, with and without the repair. This would answer the significance question.
8. Run a synthetic ground-truth test: a toy dictionary-learning problem with known features and a step-size sweep, to discriminate a thresholded-code mechanism from a generic compressive readout. Add a larger model (e.g. Gemma 2 9B or Gemma 3 4B).
