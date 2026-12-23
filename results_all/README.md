# All results in one place

Built by `python scripts/collect_results.py` from every `origin/results/*` branch plus local `runs/`. Re-run it after `git fetch`.

| file | one row per | use it for |
|---|---|---|
| `experiments.csv` | experiment id | what each experiment asked (config description), its runs and source branches |
| `runs.csv` | run | status, commit, branch, `role`, `pinned` |
| `cells.csv` | run x task x layer x dictionary x add-on x estimator family | capture at p = 1/4, 1/2, 1, 2, 4; effect of the true write-back; share of the full effect carried by U; flip rates |
| `tables.csv`, `tables/` | script-job table | fidelity, gain probes, toy models, along-U gain (small ones copied into `tables/`, large ones only under `raw/`), plus the steering, splice, natural-task and seed tables of the analyses |
| `FINDINGS.md` | question | headline number, verdict, where the paper uses it |
| `paper_check.csv` | headline number of the paper | paper value, value from `cells.csv`, match (`analysis/meta/paper_check.py`) |
| `raw/` (git-ignored) | run | the extracted files, incl. `per_pair.parquet`; `directions/*.npz` stay on the branches |

**Roles.** `canonical` = use this one. `replicate` = a second complete run of the same experiment over the same cells (rerun noise, not new evidence). `incomplete`, `smoke` = never a result.
Where the paper was computed from an older copy, that copy is `pinned` and stays canonical.

**Not covered:** the pre-harness folder `results/` (October 2026 exploratory runs, no manifests).

**Capture** = mean over DAS seeds of (mean SAE-routed effect / mean true effect), answer logit difference against the clean corrupt prompt, pairs passing `f_pilot`. Filter `family == "das8v2_kl"` and `addon == "none"` for the plain dictionary on the main subspace.

**Readings and verdicts** are not repeated here: pre-set readings in `docs/NEXT_*_PLAN.md`, per-batch results in `docs/BATCH*_RESULTS.md`, the hypothesis ledger in `paper/appendix.tex` (table of pre-set hypotheses).
Cross-experiment analyses: `analysis/meta/`.
