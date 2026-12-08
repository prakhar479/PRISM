# Batch 3 runbook (two branches)

Same mechanics as docs/BATCH2_RUNBOOK.md (setup, `--check`, smoke, run, `--record`, push). What differs:

| branch | queue / tag | analysis | where |
|---|---|---|---|
| `batch3-mechanism` | `queue/pilot-x3-server.yaml`, tag `pilot-x3-server` | `scripts/make_gain.py` | **the node that holds the batch-2 caches** (`sbatch --nodelist=<node> ...`) so DAS rotations are reused |
| `batch3-repair2` | `queue/pilot-x4-server.yaml`, tag `pilot-x4-server` | `scripts/make_repair.py` | any node/account (new node is fine) |

Both need the HF licences of gemma-2-2b, gemma-3-1b-pt (and gemma-3-1b-it for the batch-2 P21 protocol config only reads gemma-2). One tag per account for the whole batch.

```bash
git checkout <tag>; git archive origin/release golden_parts | tar x && echo 'golden_parts/' >> .git/info/exclude
bash scripts/slurm_batch2.sbatch --check
sbatch --time=04:00:00 scripts/slurm_batch2.sbatch --smoke      # every line must say SMOKE OK
sbatch scripts/slurm_batch2.sbatch                              # resubmit after a time limit
```
Smoke notes: x3 runs two phases (PCA fit + placebo stages, then P30/P31/P33 subsets + gain probe + protocol); x4 runs the Fisher first, then P34/P36 subsets and the noise protocol.
`ONLY=<ids>` expands to the dependencies (e.g. `ONLY=GP_P30`). Selectors `--only-sae a,b` are an AND of conditions; repeated `--only-sae` are an OR.

After:
```bash
python scripts/verify_pilot_runs.py --queue queue/pilot-x3-server.yaml
bash scripts/slurm_batch2.sbatch --record && git push -u origin HEAD
python scripts/make_gain.py   --runs results_server/pilot-x3-server/runs --out analysis/batch3_mechanism
python scripts/make_repair.py --runs results_server/pilot-x4-server/runs --out analysis/batch3_repair2
```
Then add rows to docs/FINDINGS_CATALOGUE.md (never delete). Expected verify warnings: P32 has no stage 3 (placebo pairs are never patched); cells below the capability gate.
