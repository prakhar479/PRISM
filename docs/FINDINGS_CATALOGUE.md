# Findings catalogue (living document; last update 2026-11-26)

One row per finding, with the evidence behind it, how far it can be trusted and what it is good for. **Add to this file after every
run; never delete a row, change its status.** Status: **S** = solid (preregistered, replicated, or large effect with its controls),
**Q** = qualified (real but confounded or single-run), **R** = rejected / closed, **O** = open (not run, or run without a decision).

Sources: PRISM = the frozen first study (docs/paper/PAPER_FINDINGS.md on branch `harness`, gemma-2-2b, Gemma Scope JumpReLU residual
SAEs, 3 synthetic tasks). BP = breadth pilot (P0-P11, results/pilot-run-20261124-pilot-b). G3 = second pilot (P12, P13, results/pilot-g3-run-
20261125-g3e). Per-pilot tables: analysis/pilot/*.csv, verdicts and caveats: analysis/pilot/VERDICTS.md, NOTES.md.
Notation: *capture* = NLDR(features-only write-back along U) / NLDR(full write-back along U), U = DAS subspace (rank 8, kl objective);
*gap* = NLDR(full_A) - NLDR(feat_A_errB), the task state lost when only the dictionary's features are copied from the clean run.

## A. What we know (S / Q)

| id | finding | evidence | status | caveat | use |
|---|---|---|---|---|---|
| S1 | **Task state is mostly carried by SAE features, not by the error.** Capture of the causal subspace is 0.55-0.96 across 3 tasks, 2 models, many layers. | PRISM R2-R3 (RS 0.75, OT 0.57, PC 0.66-0.69); BP P1 (PC, Gemma 2: 0.65-0.90), P11 (OT-v2: 0.74-0.78); BP P8 (Gemma 3: PC 0.64-0.96, OT 0.63-0.91) | S | a quarter to a half of the subspace's effect is *not* in the features: that is the "dark matter" with a task | thesis of any audit paper |
| S2 | **The missing part is small in decisions, large in logits, and task-dependent.** RS L18: flip shortfall 0.147 [0.113, 0.180] (preregistered, n=450). OT-v2: gap 0.013-0.079 (Gemma 2), 0.024-0.117 (Gemma 3). PC: 0.29-0.33 at Gemma 3 L13/L17, ~0 at L22. | PRISM R1; BP P11, P8 | S (RS), Q (others: one SAE each) | decision metrics hide logit loss (PRISM P1): report both | the size of the problem |
| S3 | **Wider dictionaries raise capture but do not close the gap.** 16k -> 65k: +0.06 to +0.10 capture; RS flip gap unchanged (+0.020 [-0.035, 0.074]). | PRISM R4; BP P1 (PC, 3 layers) | S | one SAE family | width is not the fix |
| S4 | **Error directions chosen by variance (PCA) do not find the variable; directions chosen by output sensitivity do.** Gradient-chosen directions repair: PC L12 r=8 closes 0.95 vs 0.01 for error PCA; OT L12 r=2 0.75 vs 0.02; RS L18 r=4 0.59 vs 0.28 (they tie at r=8). | PRISM R2 (error PCA needs r>=32); BP P7 | Q | P7 ran on an untagged commit (c566c86); the share-of-gap on OT is inflated (feature-only already 0.966, repair overshoots to 1.05: steering, not restoring); the gradient is task-specific (an oracle) | **core mechanism candidate** (D) |
| S5 | **SAE error is less damaging than random noise of the same norm.** splice cost / noise cost = 0.56-0.71 for English, Hindi (2 scripts), French at L12, L18. | BP E23 (4 corpora x 2 layers, 246k tokens each, CIs +-0.01) | S | gemma-2-2b 16k only; CE on generic text, not tasks | the error is *anti-aligned* with sensitive directions; a calibrated fidelity metric |
| S6 | **The native-script "excess cost" is generic fragility, not error direction.** Norm-matched noise costs 2.2x as much on Hindi (Devanagari) as English (L12 0.40 vs 0.18 nats); splice/noise is 0.71 vs 0.64. | BP E23 | S | corrects the PRISM P5 retraction chain | closes the multilingual line |
| S7 | **Dictionary family matters at a fixed site; crosscoders are worst; capture tracks reconstruction error.** Gemma 3 1B L13, people-cities, 35 cells: Spearman(capture, relative error) = -0.80; crosscoders 0.19 (below the error trend by 0.26); seed floor 0.024. | G3 P12 (43 PC cells) | Q | one task (RS skipped, OT = P14 pending); composite L0 is summed over sublayers; CE/FVU per composite not measured; tc_single replaces one MLP of 14 | benchmark across families |
| S8 | **Replacement-model error nodes carry task state.** Largest feature-only gap 0.30 (CLT + attention SAEs) with error-only NLDR 0.28 at L13; ~0.04 at L17. | G3 P12 | Q | n=1 per family at that site; one task | circuit-tracing relevance |
| S9 | **Refusal in Gemma 3 1B-IT is mostly in SAE features.** Difference-of-means direction captured 0.82-1.00 by residual SAEs at L7-22 (crosscoder 0.59-0.68); error-only NLDR 0.51 at L7 16k but ~0 at L22. | G3 P13 (11 cells, n=150) | Q | one prompt template family; answer = first token | safety angle |
| S10 | **The DAS-based capture number is only as good as its protocol.** Capture moves 0.06-0.13 across objective x seed; code-level and subspace write-back differ by up to 0.4 (PC up to 1.8); PC rank-4 held-out IIA >= 0.5 in 0% of fits; seed 1 vs 0 moved DAS-4 feature capture 0.55 -> 0.31 (PRISM P4). | BP P0; PRISM P4 | S | | differences below ~0.15 are noise: every table needs kl objective, held-out validity, >=3 seeds |
| S11 | **Running-sum causal variable is low-dimensional (rank 4-8), seed-stable, and made of ~7 recurring decoder atoms.** | PRISM R2 (16 DAS variants) | S | one model | interpretability hook |
| S12 | **Object tracking needs a no-default design.** OT-v2 keeps 74% of pairs; DAS rank-8 full-patch flip 0.23-0.41 vs random p95 ~0; the v1 design's "sufficiency" was inflated by the default answer. | PRISM P2; BP P11 | S | | OT usable in any paper |
| S13 | **KL+MSE fine-tuning of a Gemma Scope SAE cuts held-out CE delta by ~27%** (L18 0.171 -> 0.126; L12 0.116 -> 0.085). | BP PD (trained dictionaries) | Q | task effect (P4) never completed | does fixing logits fix state? |
| S14 | **Gemma 3 1B capability map:** running sum 0/60 pairs pass the filter (answer correct 10-28%, chance 10%); variable binding 2%; people-cities 40%; object tracking 62-70%; IOI 100%. | DEV CPU probe 2026-11-25; BP P8; G3 P12 (43 skipped cells) | S | 60 pairs per family | task choice for Gemma 3 |
| S15 | Smaller PRISM results: running-sum error carries graded magnitude (same-answer resampled errors beat different-answer by 0.16-0.21 at donor distance 3-4); per-pair response matrices are low-rank; error directions are task-specific, stable across templates and languages (cos 0.86-0.92). | PRISM supporting | Q | exploratory | appendix |
| S16 | **Capture dips at mid-depth, sharply, in every task (Gemma 3 1B).** Features-only capture of the rank-8 DAS subspace is >= 0.9 at both ends and falls to 0.43 (object tracking, L15), 0.50 (people-cities, L15), 0.61 (IOI, L13); it recovers to 0.82-0.92 after L17. The subspace's own effect stays 0.5-0.9 everywhere (so this is not a ratio artifact), and the decision-level gap rises at the same layers (people-cities 0.51 at L15, OT 0.23, IOI 0.27) and vanishes by L23-24. | batch 2 P20 (156 cells, 3 independent DAS seeds, seed sd <= 0.04, 2 sparsity levels); atlas_curves_P20.csv | S (Gemma 3), O (Gemma 2: P21 failed) | one model, one dictionary family; the OT recovery is abrupt (0.43 at L15, 0.90 at L16) and IOI L14 spikes to 0.99: unexplained | **headline of a depth-atlas paper (B+)** |
| S17 | **Refusal shows the same dip, smaller.** DAS rank-1 capture >= 0.9 except 0.73 at L12; difference-of-means 0.56 at L10. The difference-of-means direction has no output effect below layer 6 (full NLDR < 0.03), so its capture is undefined there. | batch 2 P22 (52 cells, Gemma 3 1B-IT) | Q | n=150 pairs, one template family | safety angle |
| S18 | **No single fidelity metric works both across depth and within a layer.** Across depth FVU (0.02 -> 0.31), CE delta (0.06 -> 0.41) and relative error rise monotonically while capture recovers after L17: Spearman(capture, FVU) = -0.54, CE -0.50, relative error +0.10 over 52 dictionaries. The noise-normalised cost (splice / noise, S5) follows the pattern (peak at L8-11): -0.77 (cell level -0.68). Within a layer (P28's 36 dictionaries) the reverse: relative error -0.86, CE -0.83, FVU -0.79, splice / noise only -0.27. | batch 2 P20, P28 + fidelity jobs | Q | correlations over non-independent dictionaries; the pre-set cell-level rule reads UNCLEAR (|rho| 0.68 < 0.7), the per-dictionary version GO | **the "fidelity is not faithfulness" result**: fidelity predicts what a width / L0 change does, alignment predicts where depth hurts |
| S19 | **Sparsity matters more than width, and most where the dip is.** Capture deviation within (task, layer): big L0 +0.048, small -0.057 (difference 0.105); width 262k +0.034, 16k -0.037 (0.071). Big minus small is +0.19 at L13 and +0.15 at L17 but +0.03 at L7 and +0.06 at L22. At L9-17 the big-L0 dictionaries (L0 ~123) capture 0.77 vs 0.62 for small (~22). | batch 2 P28 (108 cells), P20 | S | Gemma 3 1B only | what to buy a dictionary with |
| S20 | **Dictionary-training noise floor.** 24 independently trained replicates (the all-layers and subset dictionaries at L7 / 13 / 17 / 22, same width and L0): median |capture difference| 0.031, max 0.232. | batch 2 P20 vs P28 | S | the max is one cell | differences below ~0.05 are ties |

## A2. Review of batch 2 (2026-11-27: five independent reviews; reports in the session scratchpad review/*.md)

Corrections to S16-S20 (the rows above stay as written; read them through these):

| id | correction | source |
|---|---|---|
| S16' | The numbers reproduce to 1e-9, but: the right end only recovers to 0.80 / 0.87 / 0.89 (L23-25; 28% of cells >= 0.9); IOI is a DOUBLE dip (0.61 at L13, 0.99 at L14, 0.66 at L17) and its dip is weak (smoothed 0.12, argmin L13 in 50-70% of resamples; recovery vs late layers +0.08 [-0.01, 0.18]); people-cities is a broad decline from L3 (0.95) to L15 (0.50), not a localised dip; the IOI gap peaks at L17. The dip is significant against a monotone null for people-cities and object tracking (p < 0.001, Holm 0.004; smoothed dips 0.30 / 0.21). The correct noise scale is dictionary-to-dictionary (sd ~0.04), not seed sd. The H3 rule's false-positive rate under a flat null was 0.21-0.31 per task. The three tasks share one dictionary per layer, so task agreement is not replication over dictionaries; P28's independent dictionaries (task-mean 0.91 / 0.66 / 0.78 / 0.90 at L7 / 13 / 17 / 22) are. | repro, stats |
| S18' | **Across depth nothing is established**: effective n ~6-7 (lag-1 autocorrelation 0.8); splice / noise -0.77 has circular-shift p 0.12, block-bootstrap CI [-0.90, -0.27]; FVU p 0.31; relative error does not rise monotonically (0.095, 0.051 at L8, 0.198) and has no detectable association. **Within a layer** fidelity orders the width x L0 grid (relative error -0.86, permutation p 0.0007, 4 / 4 layers) but not beyond L0 and width (partial -0.13 to -0.39). | stats, repro |
| S19' | L0 +0.09-0.11 (26 / 26 layers), width +0.07 (12 / 12 pairs) hold. "Sparsity > width" is not supported (difference +0.035 [-0.018, 0.088]); "strongest at the dip" is a headroom effect (the big dictionary closes the same share of the gap everywhere, 0.38 vs 0.42). | stats |
| S20' | Floor: sd ~0.04 per dictionary (8 independent pairs, cluster CI of the median [0.017, 0.045]); ties are < 0.07-0.1; replicates share U so DAS-refit variance is excluded; the "big" pairs differ in L0. | stats, repro |
| S21 | **The dip is mostly a gain deficit, not missing information** (mechanism review, CPU, 6-30 pairs; capture reproduced r = 0.99): the SAE reconstruction of the A-B difference along U points the right way but is too short (gamma = <P dx_hat, P dx> / |P dx|^2 tracks capture, Spearman 0.96 PC, 0.92 IOI incl. the IOI L14 spike); the error along U is attenuated signal (cos 0.84-0.87 at PC L11-17, 0.23 at L20); one per-pair scalar gain (~1.4-1.5) restores capture 0.55-0.75 -> 0.91-0.97; the same deficit appears on random 8-d subspaces (so not U-specific); JumpReLU thresholds explain ~40% of its depth, not its shape. Through L16 the causal effect sits at context rows; one global-attention layer (L17) moves it to the final token. Norm growth, dictionary properties and DAS rank do not explain the shape. | mechanism |
| S22 | Reviewers' threats (literature, 42 papers; abstracts only): C3 "error is less harmful than noise" contradicts Gurnee / Engels (splice KL 2.2-4.5x equal-norm noise): state as protocol-conditional and replicate their protocol; the depth dip is open (no all-layer DAS-capture study found); C2 partly done (Gao et al.: CE does not track NMSE across layers); C4 generic-Fisher repair looks open but KL+MSE / LoRA / e2e SAEs are the baselines; C6 (error nodes) demote to appendix; reviewers will ask for a second model, a dictionary-independent baseline for the dip, a different dictionary family, a probe baseline, SAEBench / RAVEL numbers, and a CE-objective DAS robustness check ("Whose effect is it", 3 Nov 2026). | literature |
| S23 | Repair-branch review (no blockers): `sens` = top eigenvectors of sym(Cov(eps) F) is NOT a sound cost objective (synthetic cost removed at k = 2 / 8 / 32: var .29/.55/.84, fis .53/.81/.95, sens -.10/.25/.42, F^1/2 C F^1/2 .37/.79/.97); the `rnd` null is one draw per k (its cost-removed sd is 0.5-1.1x its mean); `clin` at 16k peaks near 9 GB on a 10.75 GB card; mlp / cmlp get 690 steps and no linear skip; rules fail open on NaN; P27 is scheduled last by a dependency slip. Verified: restricted predictor exact (6e-15), Fisher vs exact enumeration (0.1513 vs 0.1511), no leakage, OOM fix correct. | code review |

Open from the reviews: DAS fit pairs vs test pairs disjointness (not verified); Gemma Scope 2 technical report may already publish per-layer fidelity; P21 (Gemma 2 atlas) finished 3 of 4 workers, finalize pending.

## A3. Correction found while building batch 3 (2026-11-28): S5 and S6 were wrong

`splice_over_noise` in the E23 / PF tables is (splice cost) / (cost of splice PLUS norm-matched noise, x_hat + eta): below 1 by construction. It is
NOT the comparison of Gurnee / Engels (splice cost / cost of equal-norm random noise ALONE, x + eta), which is `ce_delta / perturb_delta` and was in the same table.

| id | corrected finding | evidence |
|---|---|---|
| S5' | **Gemma 2 2B (E23): the SAE error is 1.9-5.4x MORE damaging than equal-norm isotropic noise** (English L12 2.8x, L18 2.2x; French 4.0x / 2.6x; Hindi 3.4-5.4x at L12), which is Gurnee's result (2.2-4.5x). The earlier "0.56-0.71, the error is less harmful than noise" (S5) is retracted. **Gemma 3 1B (P20): the error is LESS harmful than noise at every layer** (splice / noise-alone 0.09 at L0, 0.91 at L9, 0.31-0.35 at L18-24, 0.24 at L25) because noise alone is expensive there (0.12-1.7 nats). The sign is model dependent; the dose-response and shuffled-error controls (batch 3, `--protocol`) are needed to say why. | E23 table, P20 PF table (this section) |
| S6' | **The native-script excess is NOT explained by generic fragility.** Noise alone costs Hindi (Devanagari) 1.3-1.5x English at L12 (0.052 / 0.060 vs 0.041) but the splice costs 2.5x (0.281 / 0.285 vs 0.114); splice / noise-alone is 5.4 / 4.8 vs 2.8 (ratio of ratios 1.7-2.0, above the pre-set 1.3 bar at L12; 1.3-1.4 at L18). The multilingual line (R3) is reopened, as a modest effect. | E23 table |
| S18'' | The depth association with the cost ratio survives with the right ratio: Spearman(capture, splice / noise-alone) = -0.79 over 52 dictionaries (layer level -0.74, n = 26; the effective n is smaller, see the stats review), FVU -0.54, CE-delta -0.50, noise-alone cost +0.30. The ratio is 0.09 -> 0.91 (L9) -> 0.33 (L18+): it peaks at L8-11, before the capture minimum (L13-15). | P20 + PF |

Consequence: R3 ("multilingual is an error-direction effect: closed") is reopened; C3 of the literature review is a protocol question we now answer (same sign as Gurnee on Gemma 2, opposite on Gemma 3).

## B. Closed directions (R): do not spend compute here

| id | claim we expected | what the data said | evidence |
|---|---|---|---|
| R1 | **Binding is a blind spot** (content kept, relations lost) | no: content, binding-swap and query-swap capture agree within +-0.04 (query is higher) at L8/12/16, 16k and 65k | BP P1 (18 cells) |
| R2 | **Magnitude goes dark** (the dense value axis lives in the error, the periodic digit code in the features) | no: the value line is captured as well as the period-10 plane (0.62-0.85 vs 0.53-0.77) and carries <= 0.13 of the resampled-error effect | BP P5 (7 cells; untagged commit, donor status backfilled) |
| R3 | Multilingual SAE failure is an error-direction effect | **reopened (A3: S6' )**: the earlier 'closed' used a mislabelled ratio | BP E23 |
| R4 | Cross-lingual CE-recovered is a comparable fidelity metric | no: the mean-ablation baseline spans 2.4-9.7 nats; script/language/corpus not separable | PRISM P5 |
| R5 | One steering vector can pass a 50% criterion on an ordinal variable | no: the one-vector ceiling is 0.353 by construction | PRISM P3 |
| R6 | Error PCA finds the missing variable | no below rank 32 (S4) | PRISM R2, BP P7 |
| R7 | A running-sum study on Gemma 3 1B | the model is at chance (S14) | G3 P12, BP P8 |
| R9 | **"Dark matter has a direction"**: a generic-text-derived k-dim subspace (Fisher-weighted sens / fis / var) with a linearly predicted error repairs the feature-only gap | **no (batch-2 Box B, 2026-12-01)**: at k = 2/8/32 every predicted add-on closes <= 0.04 of the gap, no better than random subspaces (<= 0.03); even the ORACLE projection of the true error on the k = 32 subspace closes <= 0.06 (<= 0.12 for IOI L13). H1 NO-GO on P23-P26 (Gemma 2 L6-24, 16k/65k, Gemma 3 L13/17). The error is not low-rank at these k: paper D+ as framed is dead; open: how many dimensions it needs (batch-3 ovar128/512/d) | P23-P26, branch results/b2-x2-server-run-20261126-b2r2-5-g4937efa; analysis `make_repair.py` |
| R8 | "The error stores the exact answer"; "single error direction carries binding in OT-v1"; "script, not error size, sets cost" | retracted in the PRISM audit | PRISM claims-not-to-make |

Consequence for the decision matrix of docs/PILOT_BREADTH_PLAN.md: papers **A** (taxonomy: binding / magnitude lost) and **C**
(magnitude goes dark) lose their evidence; **D** (sensitivity, not variance) is the strongest mechanism; **B** (a causal benchmark of
dictionaries) and **E** (logit fixes do not fix state) wait for P2 / P4.

## C. Open questions (O): what could still change the plan

| id | question | status of the evidence | decided by |
|---|---|---|---|
| O1 | Does a **task-agnostic** sensitivity subspace (from generic text) contain the task-relevant error, so a cheap fix exists without task labels? | S4 used task gradients (an oracle) | batch 2, branch repair |
| O2 | Is the missing part a **decoder problem** (predictable from the codes by a nonlinear map) or an **information problem** (not recoverable from codes)? | nothing: Engels et al. show linear predictability from x, not from codes, and not causally | batch 2, branch repair |
| O3 | Does capture **dip where the variable is computed** (mid-depth)? **Answered for Gemma 3 1B (S16): yes, in all three tasks.** Open for Gemma 2 2B (P21 failed on a DAS out-of-memory bug, fixed; rerun with `ONLY=P21`), and why the recovery after L17 is abrupt | P21 rerun; batch 2 repair P25 (does the sensitivity add-on repair exactly the dip layers?) |
| O4 | Do **standard metrics** predict task-state capture? **Partly answered (S18):** within a layer yes (relative error, CE, FVU), across depth no (only the noise-normalised cost). SAEBench architectures still untested | P2 (98 cells) never completed | P2 resubmit |
| O5 | Does KL+MSE fine-tuning, a linear error add-on or dense low-rank add-backs restore **state** (P4)? Linear / low-rank add-ons: NO (R9). Fine-tuning, and a difference loss as a control for the gain mechanism: P40 | P4 never completed; superseded by P40 | batch 4, branch train (T1-T4) |
| O6 | Do **attribution scores** pick the features DAS finds causal? | not run | batch 2 (stretch) |
| O7 | Do the findings hold on a **second model family** (Llama 3.2 1B) or larger Gemma (3 4B)? | Gemma 2 2B and Gemma 3 1B agree qualitatively | later |
| O8 | P5 / P7 / PD ran on commit c566c86485, which is not in the repository | provenance gap | ask what it changed |

## D. Where the data are

- Narrative record of everything to date: docs/RESEARCH_STATE.md. Batch plans: NEXT_BATCH_PLAN.md (2), NEXT_BATCH3_PLAN.md, NEXT_BATCH4_PLAN.md; analysis of batch-2 repair: `analysis/batch2_repair/` (REPAIR.md).

- Batch 2 repair (Box B): `results_server/pilot-x2-server` (branch results/b2-x2-server-run-20261126-b2r2-5-g4937efa: P23-P26 + PF complete; **P27 failed** with a GPU OOM in the clin fit (FtF/rows on 16k x 16k float64 at 10 GiB); fixed in batch3-base, rerun inside queue pilot-x4).

- Batch 2 atlas: `results_server/pilot-x1-server` (branch results/b2-x1-server-run-20261126-b2a: P20, P22, P28 + fidelity; P21 failed and is to be rerun); tables and verdicts `analysis/batch2_atlas/` (ATLAS.md).
- Published runs: `results_server/pilot-breadth-server` (branch results/pilot-run-20261124-pilot-b: P0, P1, P5, P7, P8, P11, PD, E23 as `E12`),
  `results_server/pilot-g3-server` (branch results/pilot-g3-run-20261125-g3e: P12, P13). Not yet: P2, P4 (breadth), P14 (g3).
- Derived tables: `analysis/pilot/*.csv`; verdicts: `analysis/pilot/VERDICTS.md`; how to read them: `analysis/pilot/NOTES.md`.
- Integrity check: `scripts/verify_pilot_runs.py --queue <queue> --runs <runs>` (provenance, config equality, cell coverage, nulls).
- Protocol rules every new run must follow (from S10): DAS v2 with the kl objective, held-out split, per-cell init seed, >=3 seeds,
  rank- and norm-matched random nulls, a stated write-back operator, and a frozen-random-decoder control where a dictionary is compared.
