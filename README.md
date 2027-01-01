# Sparse Autoencoders Weaken Causal Interventions, Predictably

Code and raw results for the paper (anonymous submission).

**What is measured.** We move the difference between two prompts into a model's run along a small task subspace `U`,
once directly and once through a sparse autoencoder's (SAE's) reconstruction. **Capture** is the SAE-routed effect
divided by the direct effect on the answer. The paper asks how often capture is below 1, what predicts it, and how much
of it can be recovered.

## Layout
```
code/                     implementation of the method
PREDICTIONS.md            what we expected from the extended sweep, and what happened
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

## Check the headline numbers
Needs only `pandas`, `numpy`, `scipy`. Run from the repository root.
```python
import numpy as np, pandas as pd
from scipy.interpolate import PchipInterpolator

layer = pd.read_csv("results/layer_sweep.csv")
step = pd.read_csv("results/step_sweep.csv").query("public_sae")
cells = pd.read_csv("results/second_sweep/cells.csv")
steps = pd.read_csv("results/second_sweep/steps.csv")
for name, t in [("layer sweep", layer), ("step sweep", step), ("second sweep", cells)]:
    print(f"{name}: capture below 100% in {(t.cap_100 < 1).sum()} of {len(t)} settings")

# Effective-step rule: the SAE-routed effect at the natural step equals the direct effect at step gamma
curves = {k: g.sort_values("p") for k, g in steps.groupby(["model", "task", "layer", "sae"])}
miss = []
for r in cells.itertuples():
    g = curves[r.model, r.task, r.layer, r.sae]
    direct = PchipInterpolator(np.r_[0, g.p], np.r_[0, g.direct])
    miss.append(abs(direct(r.gain_effect_weighted) / direct(1) - r.cap_100))
cells["miss"] = miss
print("mean error of the rule, in points:", (100 * cells.groupby("model").miss.mean()).round(1).to_dict(), round(100 * cells.miss.mean(), 1))

# Extended sweep: error of the rule and of two baselines, by set of settings
errors = pd.read_csv("results/extended_sweep/errors.csv")
shown = errors[errors.predictor.isin(["rule", "gain_effect_weighted", "fvu_U (fitted)"])]
print(shown.pivot(index="set", columns="predictor", values="mae").round(1))
```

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
