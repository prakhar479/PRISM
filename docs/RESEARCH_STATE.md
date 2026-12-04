# Research state, 2026-12-04 (updated; first written 2026-12-01) (everything done so far, and where it leads)

The living, row-by-row record is docs/FINDINGS_CATALOGUE.md (S = findings, R = closed, O = open; never delete rows). This file is the narrative:
what we ran, what it taught us, what we retracted, what the paper can claim today and what each pending run decides.

## 1. Timeline of work
| phase | what | where the data are | status |
|---|---|---|---|
| PRISM (Gemma 2 2B, 3 tasks) | audit of what SAE features carry of a causal task variable: capture of a DAS subspace, feature-only gap, error directions, width, resampled errors | branch `release` (anonymised single commit); RESULTS_INDEX.md | compute done, findings frozen |
| breadth pilot P0-P11 + E23 | protocol checks (P0), binding (P1), magnitude (P5), gradient-chosen error directions (P7), OT-v2 / Gemma 3 replicate (P8, P11), KL fine-tune dictionaries (PD), multilingual noise (E23) | results/pilot-run-20261124-pilot-b; analysis/pilot/ | P2, P4 never completed |
| pilot g3 (P12, P13) | dictionary families on Gemma 3 1B (SAEs, transcoders, CLTs, crosscoders, attention SAEs); refusal | results/pilot-g3-run-20261125-g3e | P14 (OT version) missing |
| batch 2, Box A (atlas) | P20 Gemma 3 depth atlas (156 cells), P22 refusal atlas, P28 width x sparsity grid, fidelity | results/b2-x1-server-run-20261126-b2a2; analysis/batch2_atlas/ | P21 (Gemma 2 atlas) failed on a DAS OOM bug (fixed), rerun in batch 4 |
| five reviews (2026-11-27) | reproduction, statistics, mechanism, literature, code review of batch 2 | session scratchpad review/*.md; catalogue A2 | done |
| batch 2, Box B (repair) | P23-P26 sensitivity-subspace repair, fidelity | results/b2-x2-server-run-20261126-b2r2-5-g4937efa; analysis/batch2_repair/ | **H1 NO-GO (R9)**; P27 failed (clin OOM), rerun in batch 3 |
| batch 3 | mechanism branch (P30 position, P31 + P35 gain add-ons, P33 PCA, P32 placebo, gain probes, difference fidelity): RESULTS IN (results/b2-x3-server-run-b3m-2; analysis/batch3_mechanism/); repair2 (review fixes, error-dimension curve, P27 rerun, noise protocol) | branches batch3-mechanism (done), batch3-repair2 | mechanism analysed, repair2 pending |
| batch 4 (built 2026-12-01, NOT yet run) | training branch (can fine-tuning with a difference loss fix it?) and atlas2 (Gemma 2 replication of the mechanism, P21) | branches batch4-train, batch4-atlas2 | to run |

## 2. What is established (read with the catalogue's caveats)
1. **Features carry most of the task state; a minority is "dark" and task-dependent** (S1-S3, S9, S12): capture 0.55-0.96; wider dictionaries raise capture but do not close the decision-level gap.
2. **Capture of the causal subspace dips at mid depth on Gemma 3 1B** in all three tasks (S16; refined in S16': people-cities is a broad decline, IOI a weak double dip). The effect sits at context rows through L16 and the final token from L17 (mechanism review).
3. **The dip tracks the gain of the reconstruction on small local differences; batch 3 confirmed the correlation and refuted the cheap fix** (S21 -> S24-S26 in the catalogue): the deficit is generic (placebo pairs and random subspaces show it equally), carried by on/off switching of latents, and a scalar / per-axis / matrix gain fitted on generic text does NOT restore capture (S25, NO-GO). Earlier statement (S21): the reconstruction of an A-B difference points the right way but is too short (gamma = <P dx_hat, P dx>/|P dx|^2 tracks capture, rho 0.92-0.96); the error along the subspace is attenuated signal; a scalar gain restores capture in the CPU check; the deficit also exists on random subspaces. Batch 3 tests this with real runs (P31 gain add-ons, P32 placebo, P33 PCA, P30 positions).
4. **Fidelity metrics order dictionaries within a layer (relative error, CE, FVU; S18') but across depth nothing is established** (effective n ~7). Sparsity and width both help capture (L0 +0.09-0.11, width +0.07); "sparsity > width" is NOT supported (S19').
5. **The error is not low-rank at the sizes we can repair** (R9, batch 2 Box B): generic-text sensitivity / variance / random subspaces with a linear predictor close <= 0.04 of the gap at k = 2-32; even the oracle projection of the true error on the k = 32 subspace closes <= 0.06 (IOI L13 0.12). The earlier "gradient-chosen directions repair" (S4) was a task-label oracle at k <= 8 on three cells and does not transfer to a label-free subspace.
6. **The noise comparison was mislabelled and is corrected** (A3): Gemma 2 2B error is 1.9-5.4x MORE damaging than equal-norm noise (Gurnee's sign); Gemma 3 1B is less harmful (0.09-0.91x). The multilingual line (R3) is reopened as a modest effect (S6').
7. **Protocol lessons** (S10, S20'): DAS capture moves 0.06-0.13 with objective x seed; require the kl objective, held-out validity, >= 3 independent seeds, rank/norm-matched random nulls; ties below ~0.07-0.1; dictionary-to-dictionary sd ~0.04; mask capture where the subspace's own effect is ~0 (EFFECT_MIN 0.15); use layer-block bootstrap for depth correlations.
8. **Capability limits**: Gemma 3 1B is at chance on the running sum, 40% on people-cities, 62-70% on object tracking, 100% on IOI (S14); object tracking needs the no-default design (S12).

## 2b. Update 2026-12-04 (batch 3 repair2, batch 3 mechanism, batch 4 partial; catalogue A4 / A5)
- The "gain deficit" wording was wrong: the reconstructed difference has the right length and the wrong direction (cosine 0.55-0.67 at mid depth); no gain helps (R10).
- The causal dark matter is information in x, not in the codes: ridge / network on x repairs it (+0.34-0.44 capture, lower CE), the same on the active codes or the reconstruction does not; the part that matters is high-rank (oracle top-variance k = 512 closes 9-94 %), label-free low-rank repair stays NO-GO (S31, S32, R9).
- Difference-aware fine-tuning is a negative result (R11); KL fine-tuning helps a little, the MSE control not at all (S33).
- Whole-difference gamma explains people-cities and IOI but not object tracking: the generic-deficit claim is qualified (C4); batch 5 measures gain / cosine ALONG the task subspace and runs the information ladder (rlin / linxh / clin / zlin / thr<p>).
- docs/CLAIMS_LEDGER.md (every claim, status, objection, settling experiment) and docs/PAPER_PLAN.md (thesis, figures, timeline, gates) are the working documents for the paper.

## 3. Closed (do not spend compute): see catalogue B
Binding blind spot (R1), magnitude goes dark (R2), error PCA finds the variable (R6), running sum on Gemma 3 (R7), single-vector steering on ordinal variables (R5), retracted PRISM claims (R8), **label-free low-rank repair of the feature-only gap (R9, new)**.

## 4. Paper options as of today
| option | claim | evidence now | decided by |
|---|---|---|---|
| **B+ causal atlas** | where in depth, for which dictionary and task, do features carry the causal variable; what predicts it | S16-S20' (Gemma 3), noise protocol corrected | P21 (Gemma 2 replication), P2 (metrics) |
| **M mechanism (new lead)** | the "dark matter" along a causal subspace is largely attenuation (gain deficit) of a correctly aimed reconstruction, not missing content; it is fixable by training / calibration, not by adding directions | S21 (CPU only), R9 (no low-rank repair) | batch 3 (P31, P32, P33, P30) and batch 4 (P40, P42, P43, P44) |
| D+ dark matter has a direction | label-free sensitivity subspace repairs | R9 NO-GO | closed unless the k-curve of batch 3 shows a moderate k suffices |
| A, C (binding, magnitude) | | R1, R2 NO-GO | closed |
| E replacement-model error nodes | S8 (n=1 per family) | P14, transcoder runs | not scheduled |
| multilingual decomposition | S6' modest effect | E23 | optional |

## 5. What each pending run decides
- **Batch 3 / mechanism**: P31 gain GO (capture >= 0.9 and +0.15 at dip layers in >= 2 of 3 tasks) => M's repair claim holds on Gemma 3; P32 placebo => is the deficit generic or answer-specific; P33 PCA => is the dip the residual stream's geometry rather than sparse dictionaries; P30 => context vs final-token row.
- **Batch 3 / repair2**: P34 / P36 oracle k-curve (ovar32/128/512/d) says how many dimensions the error needs; P27 rerun decides decoder vs information; noise protocol on all atlas dictionaries.
- **Batch 4 / train**: T1-T4 in docs/NEXT_BATCH4_PLAN.md: does KL fine-tuning beat an MSE-only control, does a label-free difference loss raise capture, does it subsume the gain.
- **Batch 4 / atlas2**: P21 + P42 + P43 + P44 replicate S16 / S21 / G3 / G4 on Gemma 2 2B (also where the running sum works).

## 6. Known open items
DAS fit vs test pair disjointness (not verified); provenance of commit c566c86485 (P5 / P7 / PD); P2 (dictionary-family sweep) and P4 (logit fixes vs state; superseded by P40) never completed; Gemma Scope 2 report may already publish per-layer fidelity; larger / other-family models (Gemma 3 4B, Llama 3.2 1B) infeasible on 11 GB cards for DAS with these settings and untested (O7); attribution-vs-DAS agreement (O6) not run.

## 7. How to reproduce the analyses
`scripts/make_atlas.py` (P20-P22, P28), `scripts/make_repair.py` (P23-P27, P34, P36), `scripts/make_gain.py` (P30-P33, P42-P44), `scripts/make_train.py` (P40); tables under analysis/batch2_atlas, analysis/batch2_repair (and batch3 / batch4 directories after the runs). Runbooks: docs/BATCH2_RUNBOOK.md, BATCH3_RUNBOOK.md, BATCH4_RUNBOOK.md. Tests: `pytest tests -q` (380+ pass).
