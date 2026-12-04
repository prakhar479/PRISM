# Batch 5: information or calibration? (and the along-subspace alignment)

Basis: docs/FINDINGS_CATALOGUE.md A4 / A5 (batch 3 mechanism, batch 3 repair2, batch 4 partial), docs/CLAIMS_LEDGER.md. Two branches off `batch5-base`, each one Slurm job on 4 x RTX 2080 Ti
(estimate 45-60 GPU-h each after the DAS correction; ~14-18 h wall). Independent of the pending reruns (P40 stage 3, P21 stage 3).

## What the data now say (and what they do not)
1. The reconstructed difference has the right LENGTH and the wrong DIRECTION (cosine 0.55-0.67 at mid depth on Gemma 3; A5). No gain can fix that (R10).
2. A ridge of the error on **x** (full rank, generic text, no labels) restores 50-100 % of the gap and lowers CE; the same ridge on the **active codes**, a network on the codes, and gains of the reconstruction do not (S31). Oracle projections on the top-variance error directions need hundreds of dimensions (S32).
3. Gamma of the WHOLE difference does not explain object tracking (gamma ~ 1.0, capture dips to 0.37): the generic-deficit story holds for people-cities (rho 0.85) and IOI (0.55) but not for object tracking, so the deficit has to be measured ALONG the task subspace (`gamma_U / cos_U / length_U`, new in gain_probe).
Open: is the information the codes lack (a) simply the mechanical effect of reinjecting a full-rank linear copy of x (then `lin` is trivial), (b) sitting just below the JumpReLU thresholds (then `zlin` / `thr<p>` repair it), or (c) in directions the encoder cannot express at all (then only x repairs it)?

## The ladder (one rung per hypothesis; all fitted on generic text only, no labels)
| rung | what it reads | what a repair means |
|---|---|---|
| `lin` | x (ridge on the error) | information is in x (reference; known to work) |
| `rlin` | x, with a RANDOM map of the same norm as lin's (null) | closes ~0 if lin's effect is not mechanical |
| `linxh` | the reconstruction x_hat | calibration: a function of the reconstruction repairs it |
| `clin` | the ACTIVE codes | the decoder is wrong (decoder problem) |
| `zlin` | ALL pre-activations z = xW_enc + b, sub-threshold ones included | the information is in the sub-threshold part |
| `thr0 / thr50 / thr75` | decode with thresholds scaled to 0 / 50 / 75 % (nothing fitted) | thresholding is the mechanism |
Pre-set verdict per (task, layer, dictionary) from the capture change dcapture (scripts/make_repair.py `ladder`): **C** calibration if linxh >= +0.15; **Z** sub-threshold if zlin >= +0.15 and (>= half of lin or thr50 >= +0.10); **X** information in x if lin >= +0.15 and neither linxh nor clin moves capture by > 0.05; **X\*** if lin works but a reconstruction-only map also moves it > 0.05; none otherwise. rlin must stay < 0.05 for any X / Z verdict to count (otherwise the lin effect is mechanical).
Decision: the paper's mechanism claim is stated as X if X or X* holds in >= 2 of 3 tasks on BOTH models (P50, P51) and rlin ~ 0; as Z if Z holds; as C only if C holds (then S31's reading is wrong and the gain story returns in a new form).

## Branch batch5-info-g3 (queue/pilot-x7-server.yaml)
- **P50** Gemma 3 1B, small L0, layers 7 / 9 / 11 / 13 / 15 / 17 / 20 / 22 x people-cities / object tracking / IOI x {base + 8 rungs}: 216 cells.
- **P53** refusal (Gemma 3 1B-IT, DAS rank 1), layers 7 / 12 / 16 / 22 x {base + lin, rlin, linxh, zlin, clin, thr50}: 28 cells.
- GP jobs (CPU): whole-difference AND along-U gain / cosine / length of every cell, including the repaired ones (does `lin` raise the cosine along U?); PF jobs: CE, FVU and the generic difference gain of every add-on dictionary.
## Branch batch5-info-g2 (queue/pilot-x8-server.yaml)
- **P51** Gemma 2 2B 16k, layers 6 / 12 / 18 / 24 x running sum / people-cities / object tracking x {base + 8 rungs}: 108 cells.
- **P52** Gemma 3 1B BIG L0 (denser), layers 11 / 13 / 15 / 17 x 3 tasks x {base + lin, rlin, linxh, zlin, clin, thr50}: 84 cells. **P54** Gemma 2 2B 65k, layers 12 / 18 x {base + lin, rlin, linxh, thr50}: 30 cells (clin / zlin need a 65k x 65k Gram matrix: omitted).

## Memory
All stage-3 workers now free each cell's bundle (batch-4 fix); add-on fits fall back to the CPU on an OOM; zlin / clin use the same chunked 16k x 16k accumulator (float64 on the device, Cholesky on the host). The per-cell log line `process RSS` shows growth.

## Not in this batch (and why)
A different training loss: the difference loss failed (R11), the diagnosis (the substituted-token pairs are large differences, and any rank-~75 local map cannot align with random directions) says a loss that targets the TASK-like small differences would need task data; that is a separate paper. Gemma 3 4B / Llama: do not fit DAS in 11 GB.
