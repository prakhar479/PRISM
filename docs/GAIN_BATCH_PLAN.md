# Effective-step batch (written before any run of `scripts/gain_batch.py`)

Commit and push this file together with the script **before** submitting, so that the predictions are dated.

## Prediction
`E_sae(p) = g(gamma_w * p)`; `g` = direct response, `gamma_w = <G, r_p> / <G, p u>`, `G` = gradient averaged over
t in {.1, .3, .5, .7, .9} on the direct path. No fitted parameter. Capture prediction = `g(gamma_w) / g(1)`.

## New in this batch
1. **Gemma 2 9B** (not used in any earlier run of the effective step): layers 9, 20, 31; five tasks; Gemma Scope 16k,
   the released L0 closest to 35 (sparser) and to 100 (denser): layers 9/20/31 use 28/36/35 and 100/68/114. 30 settings.
2. **Baselines**: FVU of the difference, FVU of the difference inside U, FVU on generic text (Pile), change in CE when
   the SAE is spliced in, L0, the gain from the gradient at the start of the path. Fitted lines are
   leave-one-(model, task, layer)-out. Unfitted: `1 - FVU_U`, `gamma_U`, `gamma_start`, `g(gamma_U)/g(1)`.
3. **Latent sets chosen without gradients** (5, 20, 100): largest summed |f_A - f_B| x decoder norm on the *training*
   pairs, one fixed set per task, layer and SAE. Compared with the attribution-chosen sets.
4. Reruns of the 160 earlier settings (Gemma 3, Gemma 2, Qwen3), so every row of the new table comes from one run.

## Expected outcomes (report whatever happens)
* E1. On 9B the effective step has mean error below 2 points and below the weighted gain alone.
* E2. On 9B it beats every fitted baseline by at least a factor of two.
* E3. FVU inside U beats plain FVU by a wide margin; the effective step still beats it. (The least certain.)
* E4. With gradient-free latent sets, the weighted gain predicts the share to within 6 points.
* E5. The reruns reproduce the earlier capture values to within 2 points on average.

## Known differences from the earlier sweep
The runner was rebuilt: the script that produced the earlier second sweep is not in the repository. Subspaces start
orthonormal; runs below the patched layer are replaced by cached states (checked against the full model in every unit);
FVU on task tokens is centred on the mean of the test tokens. E5 decides whether old and new numbers may be quoted
together; if it fails, quote only the new run.

## Order, gate and cut rule
1. `--check`, then `--smoke` (prints a runtime projection), then `--gate`, then the full run.
2. Gate (Gemma 3, layer 15, people--cities and IOI) against `results_all/gemma3_res/cells.csv`: `effect_clean` and
   `effect_full` within 1%, `cap_full` within 0.01; then `share_U` within 0.08, `das_val` within 0.10, `cap_100` and
   `gamma_w` within 0.03. A failure in the first group stops the batch.
3. If the projection is above 24 h: skip the natural-sentence stage (`NATURAL=0`); if still above, drop
   people--foods and then on/off **on 9B only**.

## Analyses fixed in advance (`analysis/gain_batch/table2.py`)
Table 2 rows; paired bootstrap of the effective step against FVU inside U (fitted and unfitted) and against the gain;
on 9B also the fitted lines trained on the three small models; latent routes; held-out halves.

## Additions (also written before any run)
5. **Architecture suite**: the 14 SAEBench 16k SAEs of Gemma 2 layer 12 (seven architectures, two sparsities), five
   templated tasks, 70 settings. Reported as its own set.
6. **A subspace not trained on the output**: the top 8 directions of the training differences (PCA, uncentred), in
   every unit. Main summary over settings where it carries at least 10% of the full effect; all settings also reported.
7. **Change in the answer's probability** as a second outcome, with the same equation on the probability response.
8. **Per pair**: each pair's effect from its own response curve and gain, against gain only and against one common ratio.
9. **Natural sentences** (country--capital, number agreement) on Gemma 2, Qwen3 and Gemma 3, run last. A task is run
   with fewer pairs if the model solves fewer, and skipped below 100 training or 50 test pairs. For country--capital only
   countries with a one-token capital are used, shuffled before the 70/30 split by country.

* E6. Across the suite, including ReLU + L1, the effective step has mean error below 2 points and below the gain alone.
* E7. With the PCA subspace (share >= 10%) it has mean error below 2 points.
* E8. On natural sentences it has mean error below 3 points.
* E9. On probability it is less accurate than on the logit difference, but still closer than the gain alone.
* E10. Per pair it is closer than one common ratio.

## Two servers
`JOB=A`: Gemma 2 9B and the Gemma 3 natural sentences. `JOB=B`: the architecture suite, the three reruns, then the
other natural sentences. The split changes where a unit runs, not what it computes. The gate runs on B; start A after
it passes. Each job analyses its own units; the numbers to quote come from `--combine` over both.

### Commands
Results land in `gain_batch_out_<job>/` in the repo (allow about 5 GB); cached states go to scratch.
```bash
git fetch && git checkout batch7-controls && git pull                                     # on both servers
bash scripts/setup_server.sh                                                              # only where .venv-harness is missing
JOB=A bash scripts/slurm_gain_batch.sbatch --check                                        # server A
JOB=B bash scripts/slurm_gain_batch.sbatch --check                                        # server B
sbatch --export=ALL,JOB=A --time=02:00:00 scripts/slurm_gain_batch.sbatch --smoke         # server A
sbatch --export=ALL,JOB=B --time=02:00:00 scripts/slurm_gain_batch.sbatch --smoke         # server B
sbatch --export=ALL,JOB=B --time=03:00:00 scripts/slurm_gain_batch.sbatch --gate          # server B
sbatch --export=ALL,JOB=A scripts/slurm_gain_batch.sbatch                                 # server A, after the gate passes
sbatch --export=ALL,JOB=B scripts/slurm_gain_batch.sbatch                                 # server B, after the gate passes
JOB=A bash scripts/slurm_gain_batch.sbatch --pack                                         # server A when done
JOB=B bash scripts/slurm_gain_batch.sbatch --pack                                         # server B when done
bash scripts/slurm_gain_batch.sbatch --combine gain_batch_A.tar.gz gain_batch_B.tar.gz    # one place, no GPU
```
