# Next steps (2026-12-02): what to do, in order

Four branches are ready, each = one Slurm job of 4 x RTX 2080 Ti. Estimated wall time (planner x 3.5 DAS correction; plan on +30 %): mechanism ~25-30 h, repair2 ~20 h, train ~14 h, atlas2 ~15 h. All fit the 96 h limit; any can be resubmitted (finished units are skipped).

## 0. Order of priority (if you only have two boxes, take 1 and 2)
| # | branch | queue / tag | why | where |
|---|---|---|---|---|
| 1 | `batch3-mechanism` | `pilot-x3-server` | tests the gain-deficit mechanism (the paper's lead): gain at all 26 layers, placebo, PCA baseline, position, dead-zone, metric-vs-capture | **the box that holds the batch-2 atlas caches** (`sbatch --nodelist=<node>`): DAS rotations are reused (otherwise +35 GPU-h) |
| 2 | `batch4-train` | `pilot-x5-server` | can training (difference loss) fix it? 24 fine-tunes + P40 | any box |
| 3 | `batch4-atlas2` | `pilot-x6-server` | Gemma 2 replication, finishes the atlas (P21), PCA / placebo / gain on Gemma 2 | any box |
| 4 | `batch3-repair2` | `pilot-x4-server` | oracle k-curve, P27 rerun (decoder vs information), noise protocol on all dictionaries | **Box B** (it holds the P27 stage-1 caches and the klft dictionaries) |

## 1. On this machine (once)
```bash
git push -u origin batch3-mechanism batch3-repair2 batch4-train batch4-atlas2
```
(SSH is blocked from my shell, so you push.) Tag each branch so a re-tag does not re-run stage 3 later: `git tag run-b3m-1 batch3-mechanism && git push origin run-b3m-1` (similarly `run-b3r-1`, `run-b4t-1`, `run-b4a-1`).

## 2. On each GPU box (same recipe; replace BRANCH/TAG)
```bash
cd ~/prism-run                       # or a fresh clone:  git clone git@github.com:prakhar479/PRISM.git prism-run
git fetch origin && git checkout <TAG>                      # one tag per box for the whole batch
git archive origin/release golden_parts | tar x && grep -q golden_parts .git/info/exclude || echo 'golden_parts/' >> .git/info/exclude
git status --short                                          # must print nothing
bash scripts/slurm_batch2.sbatch --check                    # environment, licences (gemma-2-2b, gemma-3-1b-pt), disk, queue present
sbatch --time=04:00:00 scripts/slurm_batch2.sbatch --smoke  # ~1-2 h; also downloads what the full run needs
grep -E "SMOKE (OK|FAIL)|smoke (finished|passed)" slurm-prism-b2-<jobid>.out      # EVERY line must be OK; send me the log of any FAIL
sbatch scripts/slurm_batch2.sbatch                          # the full job; after a time limit resubmit the same command
```
Progress: `squeue -u $USER`, `cat runs/_queue/<queue tag>/queue_status.md`. A cut run lacks the lowest-priority units first.

## 3. When a job finishes
```bash
.venv-harness/bin/python scripts/verify_pilot_runs.py --queue queue/pilot-x?-server.yaml
bash scripts/slurm_batch2.sbatch --record && git push -u origin HEAD      # results branch results/b2-<queue>-<tag>
```
Then tell me the branch name(s). I run the analysis (`make_gain.py` for x3 / x6, `make_repair.py` for x4, `make_train.py` for x5, `make_atlas.py` for P21), add catalogue rows, and decide the next batch from the pre-set rules in docs/NEXT_BATCH3_PLAN.md and docs/NEXT_BATCH4_PLAN.md.

## 4. Still open on your side (does not block the four runs)
- P21 finalize on the old account (superseded: P21 is rerun in `batch4-atlas2`; skip unless you want the partial results).
- DAS fit vs test pair disjointness check; what commit `c566c86485` changed (P5 / P7 / PD provenance).
- If a smoke line says `SMOKE FAIL`, do not start the full job: send the log.

## 5. What changed in the harness for memory safety (so you can expect no OOM stops)
Add-on fits (clin / mlp / gain / mgain) fall back to the CPU on a CUDA OOM; fine-tuning halves the windows per step and redoes the step; DAS, stage 2/3, fidelity, behaviour and the Fisher already backed off; the clin 16k x 16k accumulator is chunked and its Cholesky solve runs on the host. A fallback is logged (`out of memory ... refitting on the CPU`, `windows per step -> n`) and recorded (`oom_backoffs` in the training info), never fatal; a repeated failure still stops the unit and `--retry-failed` retries it.
