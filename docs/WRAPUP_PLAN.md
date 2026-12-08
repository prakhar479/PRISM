# Wrap-up plan (2026-12-04): stop exploring breadth, finish the evidence, find the paper's strong findings

Decision: **no new experiment families after batch 5.** What is left is (1) finish what is running or failed, (2) one deliberately small gap-filling batch (6) chosen by the gates below, (3) deep analysis of the data we have, (4) writing. Data freeze 20 Dec; figure freeze 5 Jan; abstract 14 Jan; paper 22 Jan.

## 1. Finish what is running (owner: you on the boxes, me on tooling)
| unit | state | command / tool |
|---|---|---|
| P40 stage 3 (batch4-train) | 2 of 4 workers killed (host RAM) | `HL_RESUME_COMMIT=<old> ONLY=P40_fin` (NEXT_STEPS A) |
| P42 + P21 stage 3 (batch4-atlas2) | 1 worker killed, P21 never ran | `HL_RESUME_COMMIT=<old> ONLY=P42_fin,P21_fin` |
| batch 5 (x7, x8) | any failed unit | **`python scripts/rerun_plan.py --queue queue/pilot-x7-server.yaml`** prints the causes (exit -9 = host RAM, CUDA OOM, traceback line) and the exact `ONLY=` / `HL_RESUME_COMMIT=` command; run it on the box before checking out a fix |
| GP jobs of batch 5 | now read the cached DAS rotations (along-U gain / cosine, sparse expressibility) and so depend on stage 3 | rerun with `ONLY=GP_P50,GP_P51,GP_P52,GP_P53,GP_P54` after stage 3 is complete |
A unit is "done" when: its queue row is `done`, `verify_pilot_runs.py` has no failure (warnings for capability-skipped cells are fine), and its results branch is pushed. Failures are retried at most twice per fix; a third failure is reported to me with the log, not retried blindly.

## 2. Batch 6 (decided 2026-12-08, built: docs/NEXT_BATCH6_PLAN.md; ONE box, ~12 h): oracle-scaled along-U write-back + slin -- the last experiments
(earlier gap-filling triggers, kept for reference; none fired except the ladder's sub-threshold ambiguity)
| trigger | batch-6 content |
|---|---|
| ladder verdict X but rlin ~ 0 not shown on Gemma 2 | `rlin` x 3 seeds (different random maps) on P51 cells |
| ladder verdict Z (zlin / thr work) | threshold scaling at finer p (10 / 25 / 50 / 75 / 90 %) and per-latent-density groups; a transcoder or crosscoder from P12 (composite: needs adapter work) |
| P21 shows no Gemma 2 dip | Gemma 2 at the layers where the batch-2 P25 capture was lowest, more pairs (n_test 150 -> 450) |
| ladder verdict C or none | atlas paper: second dictionary seed / width at the P20 dip layers to tighten the replicate floor |
Nothing else is planned: no new models, tasks or dictionary families.

## 3. Deep analysis agenda (owner: me; all on data we already have or batch 5 returns)
Ranked by how much each could change the paper.
1. **Sparse expressibility of the causal subspace (new, batch-5 GP).** For each fitted DAS direction, how much of its energy do k = 1 / 5 / 20 decoder atoms explain, against random directions? If the excess collapses at the dip layers while it is high at L3, the information is not carried by a few active latents: a direct, dictionary-level mechanism that needs no repair experiment. (gain_probe `atom_stats`, make_gain G10.)
2. **Along-subspace alignment.** gamma_U / cos_U / length_U vs capture per task and pooled (resolves the object-tracking exception, C4).
3. **The ladder** (P50-P54) with rlin as null: X / Z / C / M per cell, both models, dense and wide dictionaries.
4. **Depth effect decomposition** (S38) with a layer-block permutation test and the same decomposition on Gemma 2 (P21); what layer-level property explains the shared curve (L0, norm of the residual, effective rank of the difference, share of switching latents)?
5. **Pair-level structure** (S39): is the loss diffuse for Gemma 2 and after `lin`? Does lin repair pairs uniformly (diffuse) or only the worst ones?
6. **Metrics**: is any metric measured ALONG the task subspace (gamma_U, cos_U) a predictor across depth where FVU / CE / generic gain are not (C3)? This would be the paper's positive "use this instead" result.
7. Robustness: n pairs, seeds, estimator choice (probe-based variable) -- only analyses that reuse cached data.

## 4. Candidate headline findings (the paper's abstract is built from the survivors)
| # | finding | status | what decides it |
|---|---|---|---|
| F1 | Depth, not task, sets how much causal information the dictionary loses; the loss is diffuse across pairs | **supported** (S38, S39) | Gemma 2 replication (P21) |
| F2 | Standard fidelity metrics order dictionaries within a layer but do not predict where depth hurts | **supported** (S18', S27) | along-U metric as the positive counterpart (agenda 6) |
| F3 | The missing information is in x, not in the codes (linear skip repairs it; random-map null, codes and reconstruction do not) | **supported** (S40, S41) | slin for the 'sub-threshold' refinement |
| F4 | The causal directions are only weakly sparsely expressible (excess lowest at the Gemma 3 dip layers) | weak (S44) | -- |
| F6 | Along the causal subspace the reconstruction is aligned but attenuated; its gain tracks capture (rho 0.9) | strong, **pending oracle scaling** (S43) | batch 6 P60 / P61 |
| F5 | What does not work: gains, low-rank label-free subspaces, difference-loss fine-tuning; KL fine-tuning helps little | supported (negative) | P40 capture |
The abstract names F1 + F3 (+ F4 if it holds) as the positive results and F2 / F5 as the cautions. If F3 returns M or C, the paper is F1 + F2 + F5 (+ F4): "a causal atlas and why fidelity metrics mislead".

## 5. Packaging (starts now, runs alongside)
- Consolidate all results branches into `results-consolidated` (one commit per batch) and refresh the anonymised single-commit `release` branch after the data freeze; add the figure scripts.
- `docs/CLAIMS_LEDGER.md` is updated after every analysis; no number enters the paper that is not in the ledger with an evidence id.
- Final checks before submission: re-run `make_atlas.py`, `make_repair.py`, `make_gain.py`, `make_train.py` from the frozen branches on a clean checkout; the full test suite; the verify script on every run.
