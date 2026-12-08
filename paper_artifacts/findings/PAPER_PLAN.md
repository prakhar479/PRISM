# Paper plan (final-box update 2026-12-10; updated 2026-12-08; first written 2026-12-04): ICML 2027 (abstract 14 Jan, paper 22 Jan)

## Update 2026-12-10: the final box is in (docs/THE_STORY.md, catalogue A8)
All pre-set rules resolved in favour of the mechanism title: plin ~ 0 (not mechanical), rank curve high-rank (rank-256 truncation < 1/3), slin repairs (Z in 8/9 Gemma 3 and 4/6 Gemma 2 cells), oracle scaling = attenuation (s* = 1/capture), rank-1 DAS agrees (difference of means invalid), last-row gain tracks capture on Gemma 3. Title: *"The Codes Forget What x Still Knows: Causal Information Lost by Sparse Dictionaries Sits Below the Threshold, in High Rank"* (keep 'below the threshold' with the Gemma 2 qualifier in the text). Data are frozen; remaining work is writing, reference verification and reproduction (THE_STORY.md section 7).

## Update 2026-12-09: audit by eight angles (docs/CONSOLIDATED_FINDINGS.md) and the final box
The central claim is hardened, not changed: the last box (docs/NEXT_BATCH6_PLAN.md) adds plin (decoupled x), the rank curve, slin, the oracle scaling and a second estimator; the rules there decide the title. Positioning: Engels (linear predictability) is the closest prior; ours is the causal reading by depth / task, the null set and the rank. Cite Gurnee and explain the opposite sign on Gemma 3. Remove 'depth, not task' as a general claim (Gemma 3 only) and 'below the threshold' (untested).

## Update 2026-12-08 (batch 5 in)
Thesis, as the data now stand: **the causal information a sparse dictionary loses is linearly present in x and absent from its codes and reconstruction (ladder: lin repairs, the random-map null and every code- / reconstruction-based map do not; 50 of 58 cells, two models, dense / wide dictionaries, refusal); along the task subspace the reconstruction is aligned but attenuated and its gain tracks capture; the mid-depth dip is a Gemma 3 effect (Gemma 2 declines late and depends on the task).** Open until batch 6: whether the lost information is the sub-threshold part (slin) and whether the attenuation is pure (oracle scaling). The title must not claim 'below the threshold' unless slin says so.
Candidate title now: *"The Codes Forget What x Still Knows: Linearly Decodable Causal Information Lost by Sparse Dictionaries"*; fallback unchanged.
Gates: G-A satisfied (X in 50 / 58, rlin ~ 0: mechanism title stands, minus the sub-threshold clause); G-B resolved (Gemma 2: no dip, late decline; report two patterns); G-C resolved (KL fine-tuning: small, PC L24 +0.22: Table 2 only).

## Working thesis
Sparse-autoencoder reconstructions are used as stand-ins for a model's residual stream in causal analyses. We ask how much of a **causal** task variable the dictionary actually keeps, where in depth it loses it, and **what** it loses. Answer (to be confirmed by batch 5): the dictionary keeps most of it at shallow depth and loses up to half at mid depth; the loss is not a calibration error (the reconstructed difference has the right length) but missing **information** -- linearly present in x, absent from the codes, high-rank, concentrated just under the encoder's thresholds -- so it cannot be repaired by a gain, by a low-rank label-free subspace, or by a function of the reconstruction, only by reading x (a linear skip / error node).

Working title (to be tested against the ladder): *"What the Codes Forget: Causal Information Lost by Sparse Dictionaries Is Linearly Present, High-Rank and Below the Threshold."* Fallback title if the ladder returns C or none: *"Fidelity Is Not Faithfulness: A Causal Atlas of What Sparse Dictionaries Keep"* (atlas + negative repair results; no mechanism claim).

## Contributions (in the order we will write them)
1. **A protocol-clean causal atlas**: capture and feature-only gap of DAS subspaces for 3 tasks + refusal, 2 models, every layer (Gemma 3 1B, 156 + 52 cells; Gemma 2 2B P21 / P25), small / big L0, widths. (C1, C2) -- Fig. 1-2.
2. **Fidelity is not faithfulness**: no standard metric predicts the depth pattern; the same metrics order dictionaries within a layer. Corrected noise protocol (Gurnee's ratio): Gemma 2 worse than noise, Gemma 3 better; shuffled-error control. (C3, C11) -- Fig. 3.
3. **Mechanism**: the deficit is generic (placebo, random subspaces; qualified for object tracking), a direction not a length deficit, switch-dominated, thresholded. (C4, C5, C12) -- Fig. 4-5.
4. **Information, not calibration**: the ladder (lin / rlin / linxh / clin / zlin / thr<p>), plus the high-rank oracle curve. (C7, C8) -- Fig. 6-7 -- THE central figure.
5. **What does not work**: gains, label-free low-rank repair, KL fine-tuning (small), difference-loss training (negative). (C6, C9, C10, C14) -- Table 2.
6. Practical recommendation: report capture along the causal subspace, not FVU / CE; use a linear skip / error node when causal faithfulness matters.

## Figures and tables (source -> script)
| fig | content | data | script | status |
|---|---|---|---|---|
| 1 | capture vs depth, 3 tasks, small / big L0, Gemma 3 (+ Gemma 2) with 3-seed bands | P20, P21 (rerun), P25 | make_atlas.py | P21 pending |
| 2 | feature-only gap vs depth + refusal atlas | P20, P22 | make_atlas.py | done (Gemma 3) |
| 3 | metrics vs capture across depth (rho with block-bootstrap CIs) and within layer; noise protocol incl. shuffle | P20 / P28 + PF --protocol --diff-pairs | make_gain.py (G5, G8), make_atlas.py | done (Gemma 3); Gemma 2 PF_P21 in |
| 4 | gamma, cosine, length vs depth (whole difference and along U); placebo and random-subspace overlays | P30 / P35 / P42 / P44 GP | make_gain.py (G3, G9) | whole-diff done; along-U in batch 5 |
| 5 | switch decomposition and threshold scaling | GP (G6), P50 thr<p> | make_gain.py, make_repair.py | G6 done; thr in batch 5 |
| 6 | **the ladder**: dcapture of lin / rlin / linxh / clin / zlin / thr<p> by depth and task, both models | P50, P51, P52, P54 | make_repair.py `ladder` | batch 5 |
| 7 | oracle k-curve (32 ... d) and the label-free subspace null | P34, P36 | make_repair.py | done |
| T1 | claims ledger (docs/CLAIMS_LEDGER.md, condensed) | -- | -- | draft |
| T2 | repair attempts: gain, subspace, KL-ft, diff-loss, lin: capture / gap closure / CE | P31-P36, P40, P27 | make_repair.py, make_train.py | P40 capture pending |

## Related work to position against (verify every reference before citing)
Engels et al. 2024 (SAE "dark matter": error linearly predictable from x), Gurnee 2024 (SAE reconstruction errors are pathological: spliced error costs more than equal-norm noise), Gao et al. 2024 (scaling SAEs; CE does not track NMSE across layers), Gemma Scope / Gemma Scope 2 reports (per-layer fidelity), Karvonen et al. (SAEBench, arXiv 2503.09532; the KL fine-tuning reference previously cited here as arXiv 2503.17272 is UNVERIFIED and must be checked or removed), Geiger et al. (DAS), Korznikov et al. ("sanity checks": random decoders). Our delta: causal capture of a task variable by depth, the ladder (which input rescues the dictionary), the high-rank / below-threshold localisation, and the negative results.
Risks: (i) a ladder verdict of C or "mechanical lin" removes the mechanism contribution -> fallback title; (ii) a 2025-26 paper already measuring causal-subspace capture across all layers (search again in December; the earlier search found none); (iii) Gemma 2 dip is mild -> state it as a model difference, not a universal.

## Timeline (today 4 Dec)
| dates | work |
|---|---|
| 4-6 Dec | push batch 5; resume P40 / P42 / P21 stage 3 (fix in place); analysis scripts are ready |
| 7-13 Dec | batch 5 runs (2 boxes, ~16 h each); P40 / P21 complete; verify scripts |
| 14-18 Dec | analyse: ladder verdicts, along-U alignment, Gemma 2 atlas; update claims ledger; GO / fallback decision on the title |
| 19 Dec - 4 Jan | figures + draft (intro, method, atlas, mechanism, ladder, negatives); supplementary protocol + reproducibility (anonymised `release` branch refresh) |
| 5-12 Jan | gap-filling runs only (replicates the reviewers will ask for: a second dictionary seed, n pairs), related-work refresh, co-author read |
| 14 Jan | abstract |
| 15-22 Jan | polish, appendix, checklist, submit |

## Decision gates
G-A (after batch 5): X / X* in >= 2 of 3 tasks on both models and rlin < 0.05 -> mechanism title; Z -> same plus the threshold story; C or none -> fallback title (atlas + fidelity + negatives).
G-B (P21 finished): Gemma 2 shows a dip (capture minimum >= 0.15 below both ends in >= 1 task) -> "depth dip on two models", else "Gemma 3-specific; Gemma 2 task-dependent".
G-C (P40 capture): KL fine-tuning closes >= 0.2 of the gap beyond the MSE control -> include as a practical lever; else Table 2 only.
