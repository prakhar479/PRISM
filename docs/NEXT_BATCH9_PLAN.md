# Batch 9: generality + calibration (queue pilot-x13-server; configs/batch9/P72-P75; scripts/make_batch9_configs.py)

One queue to leave running (~16-22 h on 4 x 2080 Ti; resumable by rerunning the same sbatch line). Decisive configs first: P73, P72, P74, P75; each is finalised and published even if a later one is cut off.

## What runs
- **P73 (60 cells)**: Gemma Scope JumpReLU 16k, Gemma 2 2B layers 6/12/18/24, every released L0 variant (5 per layer), 3 tasks. Natural step + titration (p = 1/4, 1/2, 1, 2).
- **P72 (84 cells)**: the 7 SAEBench architectures at widths 4k and 65k (14 dictionaries each), layer 12, 3 tasks (P70 at other widths). SAEBench has no other layers, so "other layers" is covered by P73 (JumpReLU only) and architectures by P72/P70.
- **P74 / P75 (54 + 36 cells)**: CALIBRATION DEMO. Feature-only write-back with the label-free corrections lin and isot, vs the true write-back, at p = 1/4, 1/2, 1, 2; Gemma 3 (layers 9/11/13/15/17/22 x 3 tasks) and Gemma 2 (layers 6/12/18/24 x 3 tasks). Outputs: capture and answer-flip agreement per step size with and without correction.
- PF: FVU/CE of every P72/P73 dictionary.

Existing evidence the pre-set readings are written against (P64/P65, 5 cells of Gemma 3 L13/15/17 and Gemma 2 L12/18): base capture 0.46/0.47/0.55/0.85 at p = 1/4, 1/2, 1, 2 on Gemma 3 vs isot 0.91/0.95/0.96/0.98 and lin 0.86/0.89/0.94/0.99; on Gemma 2 base 0.58/0.62/0.77/0.93, isot 1.14/1.31/1.11/1.01 (overshoots at small steps at L12), lin 0.98/1.11/1.06/1.02.

## Readings (fixed before the data)
- **G1 (depth)**: at each of the four Gemma 2 layers, capture at the natural step is non-decreasing in L0 across the five variants (Spearman >= 0.8) and the step-size rise (p=2 minus p=1/4) is >= 0.10 at the median L0. Met at >= 3 of 4 layers -> "tracks sparsity at every depth we tested"; otherwise report which layers differ (shallow layers may have capture ~1: then the rise is undefined and that is the answer there).
- **G2 (width)**: at 4k and at 65k separately: capture below 0.9 for >= 6 of 7 architectures at the lower sparsity, rise >= 0.10 in >= 5 of 7, spread of natural-step capture among TopK / BatchTopK / JumpReLU / Matryoshka at matched L0 <= 0.05, and ReLU+L1 lowest. Met at both widths -> the architecture claim covers 4k-65k.
- **C1 (calibration)**: with isot (or lin), capture lies within [0.85, 1.15] at every p in {1/4, 1/2, 1, 2} in >= 80% of cells, and the mean absolute deviation of capture from 1 over p is at least halved relative to the uncorrected write-back. Report isot and lin separately; the Gemma 2 L12 overshoot (isot 1.3-1.5 at small steps) is expected and counts against isot there.
- **C2 (behaviour)**: flip agreement (answer switches of the corrected feature-only write-back divided by those of the true one) is within [0.8, 1.2] for lin or isot at p = 1 in >= 80% of cells where the true write-back flips at least 10% of answers; uncorrected it is lower. Not met -> state it.
- Not met is reportable: the calibration claim then reduces to "partially restores capture", and the paper keeps the repair as a diagnostic.

## Run
```
# laptop (your shell, GPG): commit and push, tag run-b9-1
git add scripts/make_batch9_configs.py configs/batch9 queue/pilot-x13-server.yaml scripts/slurm_batch2.sbatch profiles tests/harness/test_batch2_queues.py docs analysis/batch8 paper
git commit -m "Batch 9: generality + calibration queue (P72-P75, pilot-x13-server); batch 8 analysis; paper: architecture section, title" && git push origin batch7-controls
git tag run-b9-1 && git push origin run-b9-1
# box
cd ~/PRISM && git fetch --all --tags && git checkout run-b9-1
QUEUES=queue/pilot-x13-server.yaml sbatch --time=04:00:00 scripts/slurm_batch2.sbatch --smoke        # 1-2 h; then:
QUEUES=queue/pilot-x13-server.yaml sbatch --time=48:00:00 scripts/slurm_batch2.sbatch               # leave running; publishes at the end
# if cut off by the walltime: the same line again resumes; at the end  bash scripts/slurm_batch2.sbatch --record && git push -u origin HEAD
```

## TOY (CPU job in the same queue; scripts/toy_sparse_shrinkage.py, analysis/toy/analyze.py)
Ground-truth world: d=64, 128 or 256 unit features in superposition (about 6 active, log-normal magnitudes), a task variable on a rank-1 or rank-8 direction that is NOT a feature ("dense" regimes) or on an always-on feature ("atom": the control where the variable has its own latent), variable std 0.15 or 0.5. The answer is a linear readout of the U-part of x, so the true effect of a step is exact. Capture(kappa) = features-only write-back effect / true effect along U, kappa = step in units of the variable's std (1 = natural). Models trained on fresh samples: ReLU+L1, TopK, BatchTopK, JumpReLU, Gated, Matryoshka at four sparsities each (realised L0 ~ 3-40+); controls that compress without sparsity: PCA of rank 16-48 and a dense ReLU bottleneck autoencoder of width 16-48. 12 worlds (one world seed in the queue job, `--config grid`; `grid2` adds a second seed). Also recorded: lin and isot repairs, the Stein / regression slope of xhat on x along U, alpha_isot.
A 4-world pilot (1500 steps; used only to tune the sparsity coefficients and the step grid) showed capture rising with step for the sparse codes, flat for PCA and falling for the dense bottleneck; the grid is the confirmatory run. Readings (the grid, dense regimes, SAEs with realised L0 <= 40 and deficit >= 0.1 at the natural step; rise = capture at 2x minus 1/4 of the natural step):
- **T1 (sparse vs compressive)**: median rise of the SAEs >= 0.03 with >= 2/3 of models rising by > 0.01, while PCA's median rise is 0.00 (a linear map cannot depend on step size) and the dense autoencoder's median rise is <= 0; and in FVU-matched pairs (within 0.05) the SAE rise exceeds the control's by >= 0.03. Met -> step-size dependence is specific to sparse codes among compressive readouts and the mechanism claim stands. Dense-AE rise >= 0.03 -> any nonlinear compressive readout shows it: the paper keeps "compressive readout".
- **T2 (dilution)**: median |capture(kappa = 1/16) - Stein slope| <= 0.05 over SAEs (the regression-slope formula predicts the small-step capture).
- **T3 (repair)**: lin brings the median |capture - 1| below 0.05 and isot below the uncorrected one; for PCA and the dense AE isot overshoots (> 1.2) because alpha mixes in non-U directions, so isot is not a free lunch.
- **T4 (locator)**: within-world Spearman(alpha_isot, deficit) >= 0.7 in at least 2/3 of the worlds and pooled >= 0.6 -> alpha_isot is a locator when the world is controlled (which would sharpen the negative real-model result); otherwise it is not.
- Atom regime: capture ~1 for sparse codes with enough capacity (the variable has a latent), so the deficit needs a dense variable.
Run: `python scripts/toy_sparse_shrinkage.py --config grid --out /tmp/toy` locally (12 workers; measured 3.7 h per round of 12 units on a 15-thread laptop, so use the queue job) or as the queue job TOY; `python analysis/toy/analyze.py <csv> <outdir>`.

## GAIN-MATCHED ARM and the perturbation-gain probe (P76 / P77, PGP jobs; analysis/batch9/gain_matched.py)
**Idea**: the reconstruction carries a fraction gamma of a perturbation; gamma is measurable without labels, tasks or DAS; scaling the feature-space patch by 1/gamma restores the effect while keeping the patch sparse (unlike lin / isot, which add dense x terms). Pilot, existing data and post hoc (so not a test): gamma on real pair differences from the Gemma 3 atlas (13 layers) correlates with capture at Spearman 0.82 (0.82 after removing the depth trend); with s = 1/gamma applied to the 9 Gemma 3 cells of P64 (layers 13/15/17 x 3 tasks, one gamma per layer) mean capture moved 0.55 -> 1.08 and mean |capture - 1| 0.45 -> 0.10 (worst cells: object tracking L17 1.33, IOI L15 1.18). Known weak spots: gamma is a layer-level number while capture varies by task at a layer; the pair-difference gain sits below capture at deep layers (0.54 vs 0.78 at L22); batch 3 found gamma of the whole difference ~1 for object tracking at every layer.
**What runs**: P76 / P77 = the 18 / 12 base cells of P74 / P75 with feat_A_along_U_s125/150/200/300 (feature-only write-back scaled 1.25-3x; no titration x scale grid exists, so this arm is at the natural step) + the natural and titration conditions; PGP_P72..P75 = scripts/perturbation_gain.py on every dictionary (generic residuals, isotropic and data-shaped directions, rho = 0.03 / 0.1 / 0.3 / 1 of |x|); GP_P76 / P77 = gain_probe.py (gamma on the real pair differences).
**Readings (held-out cells: Gemma 3 layers 9, 11 and 22 are new to this arm and Gemma 2 is untouched; P64's three layers are not held out)**:
- **G3 (correction works)**: capture at s = 1/gamma, with gamma from the generic probe (family diff, rho 0.1; the choice of family and rho is fixed here, other values are reported as sensitivity), is within 0.15 of 1 in at least 70% of the 30 cells and its mean |capture - 1| is at most half that of the unscaled write-back.
- **G4 (pair gain)**: the same with gamma from the real pair differences (gain_probe, gamma_whole). If G3 fails and G4 holds, the correction needs pair differences, not just generic text: state that.
- **G5 (gain predicts capture)**: across the dictionaries of P72 / P73 (L0 variants and architectures) the generic gain at rho 0.1 correlates with natural-step capture at Spearman >= 0.7 within each layer (P73) / width (P72) and in P74 / P75 across layers after removing the depth trend. Fail -> the gain is a layer-level correction only and "predicts capture" is dropped.
- **G6 (honesty)**: report the cells where the matched scale falls outside the measured range 1-3 (capture then clamps to the nearest scale) and where capture exceeds 1.15 (overcorrection).
- Failure of G3-G5 is reportable: the paper then keeps the repair as a diagnostic and says the gain does not transfer.


### Toy outcome (local grid2: 12 worlds x 2 seeds, 3.7 h/round on 12 workers; analysis/toy/local_grid2/*.csv)
T1 not met (sparse rise 0.009 median in the quarter-to-double window, 48% above 0.01; PCA 0.000, dense AE -0.000; in FVU-matched pairs sparse minus control +0.02); the sign difference appears at larger steps (sparse codes rise from ~0.62 to 0.98 between 1/16 and 16 std, PCA flat 0.77, dense AE falls 0.76 -> 0.65). T2 not met (median |capture(1/16) - Stein| 0.076, Spearman 0.89). T3 partly (lin median |cap-1| 0.12, isot 0.17, dictionary alone 0.48; isot overshoots PCA / dense AE 1.30). T4 not met (within-world Spearman alpha_isot 0.59 median, pooled 0.40; FVU 0.73). Atom regime: capture 0.61-0.82, not ~1. Reported as such in App. app:toygt. The queue's TOY job (seed 0 only) will reproduce a subset of this grid.
