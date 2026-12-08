# Batch 3: why does capture dip at mid depth, and does the repair survive the review's fixes?

Basis: docs/FINDINGS_CATALOGUE.md (A2: S16'-S23 review corrections, S21 gain-deficit mechanism; A3: noise-ratio correction) and the five batch-2 reviews.
Two branches off `batch3-base`, each one Slurm job on 4 x RTX 2080 Ti. Estimated cost: the planner says ~18 / ~19 GPU-h but under-estimates DAS 3-4x,
so expect about 70-75 GPU-h each (~18-20 h wall).

## What the reviews established (the premises)
1. Capture along the DAS subspace tracks gamma = <P dxh, P dx> / |P dx|^2: the reconstruction of an A-B difference is too SHORT (error along U = attenuated signal).
2. The same deficit appears on random subspaces; the causal effect sits at context rows through L16 and at the final token from L17.
3. "The SAE error is less harmful than noise" was a mislabelled ratio. Correct (Gurnee) ratio = ce_delta / perturb_delta: Gemma 2 1.9-5.4x WORSE than noise, Gemma 3 0.09-0.91x.

## Branch batch3-mechanism (queue/pilot-x3-server.yaml; analysis scripts/make_gain.py)
Run it ON THE NODE THAT HOLDS BATCH 2's CACHES (DAS rotations `das8v2_kl_s0/s1/s2` are reused; on a new node they are refitted, ~35 extra GPU-h).
| id | question | cells |
|---|---|---|
| P30 | Position-resolved capture: final-token row vs context rows (13 layers x 3 tasks) | 39 |
| P31 | Does ONE scalar (gain / gaind, fitted on generic text) restore capture at the dip? small and big L0 | 162 |
| P32 | PLACEBO pairs (answer unchanged): is the gain deficit generic or answer-specific? (stages 1-2 only; read by gain_probe) | 26 |
| P33 | PCA rank 64 / 256 reconstruction as a dictionary-independent baseline: is the dip a property of the residual stream? | 30 |
| P35 | the gain at the 17 other layers: with P31 the capture-with-and-without-gain curve covers all 26 layers (102 cells) | 102 |
| P31 (extended) | + per-dimension (`dgain`) and full-matrix (`mgain`, ridge towards the identity) gain at L11/13/15/17: is the correction a scalar or structured? | +24 |
| GP, PF | gain probe (real vs placebo, whole and random 8-d; **switch / dead-zone decomposition**), CE / FVU / noise protocol, **difference fidelity on held-out generic pairs** | |

Pre-set rules (make_gain.py; written before the run):
- **G2 GO**: at the dip layers 11-17, capture(add-on) >= 0.9 and >= base + 0.15 for >= 2 of the 3 tasks (per L0, per add-on). **NO-GO**: capture < 0.75 at >= 2 tasks. Else PARTIAL.
- **G3**: the deficit is GENERIC if the placebo gamma is within 0.07 of (or below) the real one; ANSWER-SPECIFIC if it exceeds it by more than 0.07.
- **G4**: the dip belongs to the residual stream if the PCA dip depth (mean capture at L7, L22 minus mean at L13, L15, L17) is >= 0.1 and >= half the SAE's.
- **G6 (new, exploratory)**: gain_probe splits the reconstructed difference into latents active on both sides (magnitude change) and latents that switch on/off, and recomputes the gain with the JumpReLU threshold removed. The deficit is a DEAD-ZONE effect if removing the threshold recovers >= 0.5 of the missing gain at the dip layers; otherwise it is shrinkage of active magnitudes.
- **G7**: dgain / mgain vs gain at L11-17: the scalar suffices if neither adds > 0.05 capture.
- **G8**: `gamma_generic` (the gain on held-out generic one-token-substitution pairs, from `run_dict_fidelity.py --diff-pairs`) vs FVU, CE delta, relative error, splice/noise as predictors of capture across depth (Spearman with a 3-layer-block bootstrap): the first label-free metric that could predict where depth hurts (S18' says none does).
- Ties below the protocol noise (~0.07-0.1 in capture; effective n ~7 for depth correlations).

## Branch batch3-repair2 (queue/pilot-x4-server.yaml; analysis scripts/make_repair.py)
UPDATE 2026-12-01: batch-2 Box B returned H1 NO-GO (catalogue R9): predicted add-ons close <= 0.04 and even oracle k = 32 projections <= 0.06. So P34/P36 now mainly (a) re-test with the review's fixes (wsens, 5 random draws, k = d sanity) and (b) measure HOW MANY dimensions the error needs (ovar128 / ovar512 / ovar<d> oracle curve). The queue also reruns P27 (decoder vs information; its clin fit OOMed in Box B).
A new node is fine. The batch-2 repair question with the review's fixes:
- P34 (Gemma 3 1B, people-cities + object tracking, L7/13/15/17/22, small L0) and P36 (Gemma 2 2B canonical cells RS L18, PC L12, OT L12):
  var / fis / wsens (= F^1/2 Cov F^1/2, PSD; the indefinite `sens` kept for comparison) at k = 8 / 32, FIVE random draws (rnd32s0-4), oracles,
  a k = d sanity cell (ovar1152 / ovar2304) that must close the gap (>= 0.9, else the closure machinery is broken), lin, gain.
- Rule (make_repair.py, B3): the best of sens / fis / wsens at k = 32 closes >= 2x var (floor 0.05) AND exceeds the maximum upper CI over the five random draws;
  the CE cost must be measured and <= +0.01 (FAIL CLOSED: a missing CE measurement is not a go). GO if >= 2 (task, layer) cells hold.
- Noise protocol (PF --protocol): splice vs x + eta alone, dose-response (0.5x, 2x), shuffled error, on every dictionary of the Gemma 3 atlas (all 26 layers) and Gemma 2 (P21).

## Known open items (not run here)
P21 finalize/publish; Box B (batch-2 repair) results; breadth-pilot P2/P4; DAS fit/test pair disjointness check; provenance of commit c566c86485.
