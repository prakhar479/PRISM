# Review r6 (round 2, hostile but fair): "Sparse Autoencoders Shrink Small Causal Steps"

**Score: 4/6 (borderline accept), confidence 4/5.** Up from 3. The revision is honest and tightens the claims. The remaining problems are a framing mismatch (title and abstract vs. placebo result) and missing nulls that existing data can supply. I did not render pages; the review is from main.tex, appendix.tex, BATCH7_RESULTS.md and the file listings.

## Round-1 weaknesses -> status
| # | Round-1 weakness | Status |
|---|---|---|
| 1 | Repair is tautological (lin re-inserts x) | **Mostly fixed.** The Scope paragraph and Related Work now say the ridge re-inserts x by construction and that isot is what a skip would add. The abstract and Conclusion still say "recoverable from the encoder input but not from the sparse code" as if it were a discovery. |
| 2 | Step-size confounded (off-distribution, saturation, ratio of means) | **Partly fixed.** Status is now "post hoc", the same-p denominator is explained, and the caveat concedes compressive readouts. The abstract still uses the strawman "constant shrinkage would give a flat curve". The p=2 off-distribution issue is mentioned but not tested. Natural step variation (Q2) is not done. |
| 3 | Placebo deficit at 8/13 layers vs "causal step" framing | **Open.** The text concedes "not answer-specific" but the title, abstract and contribution list still say "causal steps". |
| 4 | Theory weakly tied; Prop. 2 unstated; Gaussianity unchecked | **Partly fixed.** It is labelled a heuristic and the "does not explain" paragraph is good. Gaussianity and tails of pre-activations are still unchecked. "Predicts" and "explains" remain. |
| 5 | Model/depth confound, pseudo-replication | **Partly fixed.** The confound is stated, a dense-dictionary axis (+0.09) is reported, and the headline is hedged. The abstract still says "falls with depth ... on Gemma 3" from one layer and two tasks. There is no capture vs L0 plot. |
| 6 | Fidelity claim overstated | **Fixed in text.** The abstract now says "we did not demonstrate". Table 1 is gone. |
| 7 | Ratio instability, DAS non-uniqueness, dormant pathways | **Open.** Numerator and denominator are not shown separately. There is no random-subspace capture null. Seed cosines of 0.26-0.6 are mentioned and Makelov is cited, but nothing is tested. |
| 8 | Pre-registration decorative | **Fixed.** Failures are reported and the post hoc range is flagged. The "pre-registered box" label could still read as confirmatory. |
| Novelty | Engels, skip transcoders, Gurnee, Wright | **Mostly fixed.** The related work is candid. "Step-size dependence not shown before" is the only novelty claim. No quantity separates threshold attenuation from L1 shrinkage. No TopK or gated test. |
| Significance | No downstream use; "up to half" generalisation | **Partly fixed.** The steering and circuit-tracing generalisation is gone. "Lose up to about 60%" is still stated in the Implications paragraph. Limitation (vi) covers the lack of downstream use. |
| Clarity | TODOs, notation, undefined symbols | **Fixed.** A grep for TODO in main.tex and appendix.tex finds nothing. The rank-law exponent is now beta. Flip capture is defined in Setup, but the abstract uses it before the definition. |
| Q4 | Random rank-8 null for capture | **Open.** |
| Q5 | Last-token vs pooled | **Fixed.** Addressed on OT, with last-row gamma and cos. |

## Remaining and new weaknesses (ranked)
1. **Framing vs. evidence.** The placebo result says the deficit is generic to small differences, yet the title and abstract sell "causal steps" and "the variable the model uses". If it is generic, the contribution is a general property of SAE write-backs, and the DAS-subspace machinery is incidental. Either show that real pairs differ from placebo pairs or retitle.
2. **The headline numbers are thin.** The 0.37-0.39 at L15 comes from two tasks and one dictionary. The step-size means come from 6 Gemma 3 layers and 4 Gemma 2 layers, picked post hoc. The p<=2 restriction and the "86-90%" figure are post hoc but appear unqualified in the abstract. Table 2's Gemma 2 p=2 interval [.80,.995] is wide.
3. **The step-size mechanism is undetermined.** The paper admits that a compressive readout gives the same curve. It could have discriminated, because the same-p denominator is already computed. The real alternative is a bias or threshold floor in absolute units. The test is whether attenuation tracks ||x_A-x_B|| at fixed p, and whether the p=2 effect survives on in-distribution pairs.
4. **Missing nulls.** There is no capture for random or other-task rank-8 subspaces, and no numerator/denominator report. Dormant-pathway concerns and ratio blow-ups at near-zero denominators (L9, late layers) are unaddressed.
5. **The theory is decorative.** The Gaussian toy "reproduces (1)-(3)", but the pre-activations are never tested for Gaussianity. The theory explains neither depth nor cell ordering (Spearman 0.34, interval spans 0).
6. **Dictionary-family generality is untested** (TopK/BatchTopK/gated, Gemma Scope skip variants), although the Discussion generalises to "thresholded codes". The Gemma 2 vs Gemma 3 contrast is 5 dictionaries.
7. **Whether the 6-13 effective-layer, post hoc null on fidelity metrics (Sec. 3) carries any evidential weight.** It is acceptable only if the abstract keeps the "did not demonstrate" wording.
8. **The isot result is arithmetic.** Capture = base + alpha exactly, so Table 3 on isotropy is partly an identity. The informative number is alpha_isot vs deficit, and that is not validated beyond 9 cells (corr .85, mostly layer). P68/P69 are not in the paper.
9. **The abstract is dense** (six sentences of numbers) and mixes confirmatory and post hoc results.

## Highest-value remaining changes

### (a) Text-only
1. Retitle or reframe to match the placebo finding (e.g. "SAE Reconstructions Attenuate Small Activation Differences"), or add a sentence in the abstract: "similar deficits appear for placebo pairs at 8/13 layers".
2. Abstract: replace "a constant shrinkage factor would give a flat curve" with "the curve does not discriminate threshold dilution from compressive readouts". Mark the 86-90% as "post hoc, p<=2". Say "on these two dictionaries" next to the depth claim.
3. Abstract and Conclusion: recast "recoverable from the encoder input, not the code" as expected from an affine skip. Report the clin/linxh decrease as a confirmed prediction, not a finding.
4. Replace "explains"/"predicts" in Sec. 5 with "is consistent with", and state the Gaussian assumption in the main text.
5. Drop or qualify "up to about 60%" in Implications. Define flip capture before first use in the abstract. Make clear that "pre-registered box" does not mean confirmatory results.

### (b) From existing data
6. **Natural step variation.** Per-pair attenuation vs ||x_A-x_B|| at p=1. Use `paper_artifacts/tables/T12_pair_level_shortfall.csv` and the pair-level frames behind `analysis/batch7/titration_cells.csv`. This addresses Q2 and item 3.
7. **Numerator and denominator per layer**, to rule out ratio instability. Use `T01_atlas.csv` if the columns exist, otherwise the cells in `analysis/batch7/arms_cells.csv` and `titration_cells.csv`. Flag layers whose denominator is within noise.
8. **Placebo vs real contrast with CIs**: `T09_placebo_vs_real.csv`. Test whether the real-pair deficit exceeds the placebo deficit at the dip layers. This decides item 1.
9. **Capture vs L0** across the two Gemma 3 dictionaries (`T01_atlas.csv`, `T22_control_fidelity.csv`), plotted per layer.
10. **Check Gaussianity and tails** of pre-activations using the `threshold_stats` output (`analysis/batch7/ts_log.txt` and `results/` cache). Use it to bound the Stein heuristic.
11. **alpha_isot vs deficit across all cells in `T18_final_ladder_P62/P63.csv`**, with layer fixed effects, before the P68/P69 claim is written.
12. A **seed-pair capture agreement vs DAS cosine** check, from `T10_noise_protocol.csv`. It supports the "subspace is not unique but capture is stable" line.

### (c) New compute
13. **Random rank-8 and cross-task rank-8 subspace capture** at the dip and clean layers. This is the single most important null (Q4).
14. **A TopK/BatchTopK or gated SAE at matched L0**, to test generality of the "thresholded codes" claim (Q3).
15. **In-distribution small-step test**: natural small-difference pairs, or p in [0.5,1.5] on interpolated pairs, to separate attenuation from off-distribution effects at p=2.
16. P68/P69 (all 38 layers): validate alpha_isot as a label-free locator. If it works it turns a null into a contribution. Otherwise cut it from the paper.
17. If feasible, add one downstream application: a circuit-style patch that fails or succeeds because of step-size attenuation.

**What would move this to 5:** items 6, 8, 13 and 2-3 together, showing the effect is step-size-driven, differs from a generic floor, and does not appear for arbitrary subspaces.
