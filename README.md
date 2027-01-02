# Sparse Autoencoders Weaken Causal Interventions, Predictably

Code and raw results for the paper (anonymous submission).

**What is measured.** We move the difference between two prompts into a model's run along a small task subspace `U`,
once directly and once through a sparse autoencoder's (SAE's) reconstruction. **Capture** is the SAE-routed effect
divided by the direct effect on the answer. The paper asks how often capture is below 1, what predicts it, and how much
of it can be recovered.

## Layout
```
code/                     implementation of the method
analysis/check_paper.py   recomputes the numbers in the paper from results/ and compares them with the printed values
PREDICTIONS.md            what we expected from the extended sweep, and what happened
docs/EXTENDED_SWEEP_PLAN.md   the plan of the extended sweep, written before its runs
results/                  one row per setting (model, task, layer, SAE); columns in results/README.md
  layer_sweep.csv         252 settings at the natural step
  step_sweep.csv          254 settings at several step sizes (224 use public SAEs: column public_sae)
  second_sweep/           160 settings at 13 step sizes
  second_sweep_rerun/     the same 160 settings run again, with held-out analysis and per-pair values
  linear_map.csv          30 settings with and without a linear map added to the reconstruction
  extended_sweep/         324 settings with more baselines: adds Gemma 2 9B, 14 SAEs of seven architectures,
                          natural sentences, an untrained subspace and probability as a second outcome
  gain_first_sweep.csv    plain gain against capture, 48 settings
  sae_in_loop.csv         30 settings with the reconstruction spliced into the run
  map_controls.csv        what the linear map must take as input to help
  sae_fidelity.csv        reconstruction error of the one-suite SAEs on generic text
  saes.csv                the released file behind every SAE name (154 public SAEs)
```

## Where the numbers are
| In the paper | File | Columns |
|---|---|---|
| Layer profiles; capture by layer tables | `layer_sweep.csv` | `cap_100` |
| Step-size results | `step_sweep.csv` | `cap_25` ... `cap_200` (p = 0.25 ... 2) |
| Architecture comparison (capture, FVU) | `step_sweep.csv` (`_sb_` SAEs), `sae_fidelity.csv` | `cap_100`, `fvu` |
| Baselines, 9B, architectures, natural sentences | `extended_sweep/errors.csv`, `extended_sweep/settings.csv` | `predictor`, `mae`; `obs`, `rule` |
| Predicting capture from gains | `second_sweep/cells.csv`, `second_sweep/steps.csv` | `gain`, `gain_effect_weighted`, `direct`, `capture` |
| Flipped answers | any sweep | `flip_true_*` (direct), `flip_feat_*` (through the SAE) |
| Linear map added to the reconstruction | `linear_map.csv` | `linear_map`, `cap_100` |
| Gain and error in the first sweep | `gain_first_sweep.csv` | `capture`, `gamma_U` (the paper's 40 matching settings are all but Gemma 3 object tracking) |
| SAE in the loop | `sae_in_loop.csv` | `patch`, `splice`, `whole_splice` |
| Linear-map controls | `map_controls.csv` | `map_input`, `cap_100_alone`, `cap_100_with_map` |
| Held-out check | `second_sweep_rerun/heldout.csv` | `capture`, `rule`, `heldout_miss` |
| Distinct settings; cases at or above 100% | all sweeps, `saes.csv` | `cap_100`; `repo`, `file`, `saebench_arch` |
| Direction and length of the change | `gain_first_sweep.csv` | `cos_U`, `length_U` (squared ratio) |
| Weak subspaces | `extended_sweep/settings.csv` | `das_val`, `share_U` |
| Error with fewer step sizes | `second_sweep/cells.csv`, `extended_sweep/cells.csv` | `effect_U_*`, `gain_effect_weighted` |
| Spread over subspace fits; fewer gradients | `second_sweep_rerun/per_pair/` | `seed`, `n0.5`, `d0.5` |
| Latents that were silent before the patch | `second_sweep/steps.csv` | `new_latent_share` |
| Errors by task; FVU on task tokens and generic text | `extended_sweep/settings.csv` | `gain_effect_weighted`, `rule`, `obs`; `fvu_task`, `fvu_generic` |

## Check the numbers
Needs only `pandas`, `numpy` and `scipy`, and takes a few seconds on a CPU.
```bash
python analysis/check_paper.py
```
Each line shows a recomputed value, the value in the paper and `OK` or `DIFF`. The script covers the counts and layer
profiles, all predictors of capture, held-out pairs, flips, recovery with a larger step, and the additional analyses of
the appendix. `--table` prints the table of errors by task. Not covered: bootstrap intervals, whole states and sets of
latents (stored in `extended_sweep/latents.csv`), and the tests on the first step sweep.

## Run one setting
One GPU. Downloads the model and SAE from the Hugging Face Hub (Gemma models require accepting their licence).
```bash
pip install -r requirements.txt
python code/run.py --model Qwen/Qwen3-1.7B-Base --layers 12 --tasks entity_track \
    --sae "k50=Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50::layer{L}.sae.pt:50"
```
The extended measurements, including the natural-sentence tasks, are in `code/extended.py` (one model, layer and task):
```bash
python code/extended.py --model google/gemma-2-9b --layer 20 --task ioi_control \
    --sae "sparse=google/gemma-scope-9b-pt-res::layer_20/width_16k/average_l0_36/params.npz"
```
`--sae` takes `NAME=repo::file`, with the repository and file from `results/saes.csv`. The formats are described at the
top of `code/saes.py` (for SAEBench files add `#ARCH`, the `saebench_arch` column). Output goes to `out/cells.csv` and `out/steps.csv`.

## How the code relates to the results
`code/` is a compact implementation of the method. **The stored results were produced by earlier or larger versions of
the code** (the extended sweep by a multi-GPU runner, which `code/extended.py` matches on a small test model), so a new
run will not match them digit for digit. The extended sweep repeats the second sweep: Gemma 3 matched to four decimals,
Gemma 2 within 1.6 points and Qwen3 within 0.3 points on average. The layer and step sweeps used an older code base,
including its own prompt generators (also for the running-sum task), which is not part of this release.
Per-pair files of the extended sweep are left out because of their size.
SAEs trained or fine-tuned for the study are listed in `results/saes.csv` but their weights are not included.

## Correction
In an earlier version of `extended_sweep/errors.csv`, `robustness.csv`, `paired.csv` and `latents.csv`, the rows for the
natural sentences grouped settings by task and layer number without the model, so that the same layer number in two
models was left out of a fit, or resampled, together. The grouping is now by model, task and layer, as everywhere else.
This changes the fitted lines for natural sentences by at most 0.2 points for capture and 1.0 points for sets of
latents. The effective step has nothing fitted, so its errors are unchanged. In `latents.csv`, the intervals of `rule`
and `gain_effect_weighted` for natural sentences still use the old grouping, because their errors per setting are not
stored.
