# Batch 4: can training fix it, and does the mechanism hold on the second model?

Basis: docs/RESEARCH_STATE.md. R9 closed the post-hoc low-rank repair; S21 says the deficit is attenuation. Batch 3 tests the mechanism and post-hoc calibration on Gemma 3 1B;
batch 4 asks the next two questions and does not depend on batch 3's outcome. Two branches off `batch4-base`, each one Slurm job on 4 x RTX 2080 Ti (estimate ~60-70 GPU-h each after the 3-4x DAS correction).

## Branch batch4-train (queue/pilot-x5-server.yaml; analysis scripts/make_train.py) - any node
Question (catalogue O5, replaces the never-run P4): does fine-tuning the dictionary change task-state capture, and does a label-free DIFFERENCE loss do what the scalar gain does post hoc?
- 24 fine-tunes of the Gemma Scope 2 2B 16k SAEs (layers 12, 18, 24; `scripts/train_dictionary.py`): `klft` (published KL+MSE recipe), `mseft` (MSE-only, same schedule: the control for "extra training"), `klftd1` / `klftd3` / `klftd10` (KL+MSE + difference loss, lambda 1 / 3 / 10: a dose-response), `mseftd1`, and two independent-seed replicates (`klftr`, `klftd3r`) that give the noise floor of the training itself.
  Difference loss: for one-token-substitution pairs of generic text (t, t'), the relative error |dx_hat - dx|^2 / |dx|^2 over positions from the change on; scaled to the MSE; no task labels, no task text.
- P40: RS L18, PC L12 / L18 / L24, OT L12 / L18 x nine dictionaries (Gemma Scope + eight) x {plain, gain} + `dgain` / `mgain` on Gemma Scope: 120 cells, 3 DAS seeds. GP_P40 (gain + switch / dead-zone decomposition on the real pairs), PF_P40 (held-out CE / FVU and the generic difference fidelity `gamma_generic` of every dictionary: did training raise it?).
- Pre-set rules (make_train.py; cells with base gap >= 0.05; "holds" = >= 3 cells):
  T1 KL matters beyond extra training: capture(klft) - capture(mseft) >= bar, bar = max(0.10, 2 x the median |capture difference| between independent training seeds).
  T2 the difference loss helps: best of klftd1 / klftd3 / klftd10 beats klft by >= bar capture AND >= 0.05 lower gap AND CE delta not worse than +0.02 (fail closed if CE is missing).
  T3 training subsumes the gain: |gain effect on the best difference dictionary| <= 0.05.   T4 the gain still helps the published recipe: klft + gain >= +0.10.
- Risks: one-token substitution pairs of generic text may be too unlike the task's entity-swap pairs (then T2 fails and that is informative); the difference loss on random positions alone reduces to MSE, which is why the pairs are matched.

## Branch batch4-atlas2 (queue/pilot-x6-server.yaml; analysis make_atlas.py for P21, make_gain.py for the rest) - any node
- P21 (rerun of the failed Gemma 2 atlas; configs/batch2/P21.yaml, 96 cells): does the mid-depth dip (S16) exist on the model where the running sum works?
- P42: gain / gaind add-ons (and dgain / mgain at L12 / L18) with position-resolved conditions on Gemma 2 (8 layers x 3 tasks, 84 cells); P43: PCA baseline (rank 64 / 256, layers 6 / 12 / 18 / 22, 24 cells); P44: placebo pairs (stages 1-2) read by gain_probe --all-test.
- Rules: the same G2-G4 rules as batch 3 (docs/NEXT_BATCH3_PLAN.md), applied at Gemma 2's dip layers (read from P21: the layers where capture is minimal, not a priori).
- Dropped from this batch: P2 (the breadth pilot's family sweep; entangled with that queue's P0 / P5 chain and with SAEBench downloads) stays open (O4); Gemma 3 4B / Llama (O7) do not fit DAS on 11 GB cards.

## Exploratory additions shared with batch 3
`--diff-pairs` in PF jobs (generic difference fidelity `gamma_generic`, near / far positions, random subspaces), the switch / dead-zone decomposition in `gain_probe.py`, the structured gains `dgain` / `mgain`, and make_gain's G6-G8 tables (docs/NEXT_BATCH3_PLAN.md). On Gemma 2, P21 + PF_P21 (with --diff-pairs) give the first test of `gamma_generic` as a predictor of capture across depth on the second model.
