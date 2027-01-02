# Columns

**Names.** Tasks: `people_cities` (people-cities), `people_foods`, `entity_track` (object tracking), `add_chain` (running
sum), `switch_state` (on/off), `ioi_control` (indirect-object identification), `country_capital`, `number_agreement`.
SAEs: `small` / `big` are the sparser / denser Gemma Scope 2 SAEs, `standard` is ReLU + L1, `k50` / `k100` are TopK
with 50 / 100 latents, `_l040` means about 40 active latents, `_sb_` marks the one-suite SAEs (SAEBench).

**Repeated settings.** Where a setting was measured more than once in the step sweep, the earliest run is listed.

A **setting** is one model, task, layer and SAE. `A` and `B` are the two prompts of a pair; the effect is the change in
`logit(answer A) - logit(answer B)` when a difference is added to the run on `B`. `p` is the step size: the multiple of
the difference `x_A - x_B` that is added (1 = the natural step). In column names, `_100` means p = 1, `_25` means p = 0.25.
Values are averaged over pairs and over the subspace fits (`n_seeds`).

| Column | Meaning |
|---|---|
| `model`, `task`, `layer`, `sae` | the setting; `saes.csv` gives the released file of each `sae` |
| `n_pairs`, `n_seeds` | test pairs, independent subspace fits |
| `effect_U_<p>` | effect of the direct patch along `U` |
| `cap_<p>` | capture: SAE-routed effect divided by direct effect |
| `effect_full`, `cap_full` | the same for the full difference, without a subspace |
| `effect_clean`, `D_clean_A`, `D_clean_B` | logit differences of the unpatched runs |
| `share_U` | share of the full effect carried by `U` |
| `flip_true_<p>`, `flip_feat_<p>` | fraction of pairs whose answer flips: direct patch, SAE-routed patch |
| `gain` | gain of the SAE along `U`, all tokens pooled |
| `gain_last`, `gain_effect_weighted` | the same at the answer token only; with tokens weighted by their effect |
| `das_val` | held-out accuracy of the fitted subspace |
| `fvu_task`, `l0_task` | SAE reconstruction error and active latents on the task's tokens |
| `rise2` | change in capture between the smallest and largest of the four main steps |
| `public_sae` | `False` for SAEs trained or fine-tuned for the study |

`steps.csv`: one row per setting and step size; `direct`, `sae` are the two effects, `capture` their ratio,
`new_latent_share` the part of the SAE-routed change that comes from latents inactive before the patch.

`second_sweep_rerun/per_pair/<model>/<task>_L<layer>.csv.gz`: one row per pair, step and route (`seed` = subspace fit,
`pair` = index of the test pair; `direct` / `sae` = effect of that pair, `flip_true` / `flip_feat` = whether its answer
flipped; `d<t>` and `n<t>` = derivatives of the effect at a fraction `t` of the patch, used for the effect weighting;
`num`, `den` = the two sums of the plain gain; `route` = the full subspace (`U`), the whole difference (`full`,
`full_direct`) or only the `k` most relevant SAE latents (`top<k>`).

`sae_fidelity.csv`: `fvu`, `l0_real`, `ce_delta` (loss increase when the reconstruction is spliced in) on generic text.

`gain_first_sweep.csv`: `gamma_U` / `gamma_whole` = gain of the SAE along `U` / on the whole difference; `cos_U`,
`length_U` = cosine, and squared ratio of the lengths, of the reconstructed and true differences along `U`
(so `gamma_U = cos_U * sqrt(length_U)`).

`sae_in_loop.csv`: `patch` = capture; `splice` = capture when the whole residual is first replaced by its
reconstruction; `whole_splice` = the same for the full difference; `true_effect` = the direct effect in logits;
`sae_in_loop_shift` = how much the replacement alone moves the answer (`base_shift_over_effect`: relative to it).

`map_controls.csv`: capture of the SAE alone and with a ridge map, fitted to predict the SAE's error from `map_input`,
added to its output.

`second_sweep_rerun/heldout.csv`: `capture` observed, `rule` predicted by the effective step, `weighted` the
effect-weighted gain, `heldout_miss` and `halves_differ` from splitting the test pairs in two; `small_*` uses gains from
small steps; `full_*` and `top<k>_*` repeat the comparison for the whole difference and for the `k` most relevant latents.

## extended_sweep/
`set` is the group of settings: `gemma2`, `gemma3`, `qwen` (the reruns), `gemma9`, `suite`, `natural`; "three models" is
the first three together. `_sp` / `_de` SAEs on 9B are the sparser / denser ones.

* `cells.csv`, `steps.csv`: as above, plus `fvu_diff` (FVU of the difference `x_A - x_B`), `fvu_U` (the same inside `U`),
  `fvu_generic` and `ce_delta_generic` (FVU and loss increase on generic text), `gain_start` (gain from the gradient at the
  start of the path), `cap_prob` (capture of the change in answer probability), `cap_top<k>` / `cap_fix<k>` (only `k`
  latents, chosen with / without gradients), `pca_*` (the untrained subspace: top principal components of the differences).
* `settings.csv`: one row per setting with `obs` (observed capture), `rule`, `rule_plain`, `rule_start` and every predictor.
* `errors.csv`: mean absolute error in points of each predictor, with a 95% bootstrap interval over (model, task, layer).
  "(fitted)" predictors are lines fitted leaving out one (model, task, layer) at a time. The suite has only five such
  groups, so read its intervals with care.
* `paired.csv`, `robustness.csv` (probability; untrained subspace), `latents.csv`, `per_pair.csv`, `heldout.csv`,
  `transfer_9b.csv` (lines fitted on the small models, applied to 9B), `reproduction.csv` (against `second_sweep/`).
