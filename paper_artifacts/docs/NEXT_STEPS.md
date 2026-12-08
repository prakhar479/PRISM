# Next steps (final, 2026-12-10): NO MORE EXPERIMENTS. Writing, reference verification, reproduction (docs/THE_STORY.md section 7).

(Archive of earlier run instructions below.)

State: batch 3 and 4 results are in and analysed (docs/FINDINGS_CATALOGUE.md A4 / A5, analysis/batch3_mechanism, analysis/batch3_repair2, analysis/batch4_partial). Three things are unfinished on the boxes (a host-RAM bug killed stage-3 workers; fixed): **P40** (batch4-train), **P42 + P21** (batch4-atlas2). Batch 5 (information ladder) is built on two new branches and can start in parallel on free boxes.

## 0. Status 2026-12-08
Done and analysed: P40 (rerun), P42 + P21 (fresh node), batch 5 ladder (P50-P54). Nothing is running. **One box left: the final box** (`batch6-final`, queue pilot-x9, one 4-GPU job, ~12-14 h; docs/NEXT_BATCH6_PLAN.md):
```bash
# dev machine
git push -u origin batch6-final && git tag -f run-b6-1 batch6-final && git push -f origin run-b6-1
# any free box
git fetch origin --tags && git checkout run-b6-1 && git status --short
git archive origin/release golden_parts | tar x && grep -q golden_parts .git/info/exclude || echo 'golden_parts/' >> .git/info/exclude
bash scripts/slurm_batch2.sbatch --check
sbatch --time=04:00:00 scripts/slurm_batch2.sbatch --smoke          # every line SMOKE OK
sbatch scripts/slurm_batch2.sbatch
bash scripts/slurm_batch2.sbatch --record && git push -u origin HEAD       # when done; send me the branch
```
If a unit fails: `python scripts/rerun_plan.py --queue queue/pilot-x9-server.yaml` on that box.
The sections below (A, B) are the earlier instructions, kept for reference; they are done.

## A. Finish the interrupted runs (fix is on `batch4-train` / `batch4-atlas2`, tags run-b4t-3 / run-b4a-2)
```bash
# batch4-train box:   OLD=$(git rev-parse 6fe0210)
git fetch origin --tags && git checkout run-b4t-3 && git status --short
bash scripts/slurm_batch2.sbatch --check
HL_RESUME_COMMIT=$OLD ONLY=P40_fin sbatch scripts/slurm_batch2.sbatch
# batch4-atlas2 box:  OLD=<full commit of the b4a-1 run: git rev-parse HEAD BEFORE checking out the new tag>
git fetch origin --tags && git checkout run-b4a-2 && git status --short
HL_RESUME_COMMIT=$OLD ONLY=P42_fin,P21_fin sbatch scripts/slurm_batch2.sbatch
```
Watch the log for `cell ... done: process RSS X GiB, 0 bundles held`: RSS must stay flat. Then `verify_pilot_runs.py`, `--record`, push, send me the branch names.

## B. Start batch 5 (two free boxes; any node; ~14-18 h each)
```bash
git push -u origin batch5-info-g3 batch5-info-g2
git tag run-b5g3-1 batch5-info-g3 && git tag run-b5g2-1 batch5-info-g2 && git push origin run-b5g3-1 run-b5g2-1
# on each box (TAG = run-b5g3-1 or run-b5g2-1):
git fetch origin --tags && git checkout <TAG> && git status --short
git archive origin/release golden_parts | tar x && grep -q golden_parts .git/info/exclude || echo 'golden_parts/' >> .git/info/exclude
bash scripts/slurm_batch2.sbatch --check
sbatch --time=04:00:00 scripts/slurm_batch2.sbatch --smoke      # every line SMOKE OK, else send me the log
sbatch scripts/slurm_batch2.sbatch                              # same command again after a time limit
```
Priority if you have ONE free box: batch5-info-g3 (it settles the central claim; Gemma 3 is where the dip is).
After: `bash scripts/slurm_batch2.sbatch --record && git push -u origin HEAD`; tell me the results branch.

## B2. If a batch-5 (or any) unit fails
```bash
python scripts/rerun_plan.py --queue queue/pilot-x7-server.yaml        # on the box that ran it; reads runs/_queue/<tag>/queue_status.md and the unit logs
```
It prints each failed / skipped unit with its cause (exit -9 = host RAM, CUDA out of memory, last traceback line) and the exact rerun command (`HL_RESUME_COMMIT=<old commit> ONLY=<ids>`). The batch-5 GP jobs (CPU, minutes) must be rerun after stage 3 completes: `ONLY=GP_P50,GP_P53` (x7) / `ONLY=GP_P51,GP_P52,GP_P54` (x8); they now also write the along-subspace gain / cosine and the sparse-expressibility columns. See docs/WRAPUP_PLAN.md.

## C. Not blocking
batch3-repair2 / batch3-mechanism boxes are free. Optional later: Gemma 2 PCA at matched FVU; a second dictionary seed for the ladder.

## D. What I do next (without waiting)
Refresh the figures that exist (atlas, metrics, noise, oracle k-curve, switch / alignment), keep docs/CLAIMS_LEDGER.md and docs/PAPER_PLAN.md current, and prepare the along-subspace and ladder analyses so batch-5 results turn into verdicts in one command: `python scripts/make_repair.py --runs <x7 runs> --out analysis/batch5_g3` and `python scripts/make_gain.py --runs <x7 runs> --out analysis/batch5_g3_gain`.
