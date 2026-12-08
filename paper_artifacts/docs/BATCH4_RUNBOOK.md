# Batch 4 runbook (two branches)

Same mechanics as docs/BATCH2_RUNBOOK.md / BATCH3_RUNBOOK.md (HF licences for gemma-2-2b, `~/.hf_token`, clone + `git archive origin/release golden_parts`, `--check`, smoke, run, `--record`, push).

| branch | queue / tag | analysis | where |
|---|---|---|---|
| `batch4-train` | `queue/pilot-x5-server.yaml`, tag `pilot-x5-server` | `scripts/make_train.py` | any node (trains ten dictionaries first) |
| `batch4-atlas2` | `queue/pilot-x6-server.yaml`, tag `pilot-x6-server` | `scripts/make_atlas.py` (P21), `scripts/make_gain.py` | any node |

```bash
bash scripts/slurm_batch2.sbatch --check
sbatch --time=04:00:00 scripts/slurm_batch2.sbatch --smoke      # every line must say SMOKE OK
sbatch scripts/slurm_batch2.sbatch                              # resubmit after a time limit; one tag per account for the whole batch
```
x5 smoke: three-step fine-tunes at layer 18 (all five recipes), then P40 / gain probe / fidelity on the running-sum cell. x6 smoke: PCA fit + placebo stages, then P42 / P21 / P43 subsets.
After: `python scripts/verify_pilot_runs.py --queue queue/pilot-x?-server.yaml`, `bash scripts/slurm_batch2.sbatch --record && git push -u origin HEAD`, then
`python scripts/make_train.py --runs results_server/pilot-x5-server/runs --out analysis/batch4_train` and
`python scripts/make_gain.py --runs results_server/pilot-x6-server/runs --out analysis/batch4_atlas2` (+ `make_atlas.py` for P21). Add rows to the catalogue, never delete.
Expected verify warnings: P44 has no stage 3; cells under the capability gate.
