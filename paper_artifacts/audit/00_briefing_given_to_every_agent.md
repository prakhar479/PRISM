# Data map for the swarm (read-only; write ONLY to /tmp/claude-1002/-home-prakhar-dev-legend479-MILP-prism-sae-dark-matter/7a573450-dd0b-4788-b49e-ed5d9beb57d0/scratchpad/swarm/<your-name>.md)
Python with pandas/numpy/scipy-less: use  PY=/tmp/claude-1002/-home-prakhar-dev-legend479-MILP-prism-sae-dark-matter/7a573450-dd0b-4788-b49e-ed5d9beb57d0/scratchpad/venv/bin/python   (run scripts with `$PY -I`-free normal mode; never run anything from the data directories)
Repo: /home/prakhar/dev/legend479/MILP/prism_sae_dark_matter  (READ the docs, do NOT edit repo files, do NOT run git commands that change state)

## Project in one paragraph
We study how much of a CAUSAL task variable survives in a sparse-autoencoder (SAE) reconstruction of a language model's residual stream. Causal variable = a rank-8 DAS subspace U (distributed alignment search, 3 independent seeds, kl objective, held-out validity). capture = NLDR(features-only write-back along U) / NLDR(full write-back along U); gap = NLDR(full_A) - NLDR(feat_A_errB) = the task state lost when only the dictionary reconstruction is copied from the clean run. Models: Gemma 3 1B (Gemma Scope 2 SAEs, 26 layers, small/big L0) and Gemma 2 2B (Gemma Scope, 16k/65k). Tasks: people-cities (PC), object tracking (OT), IOI, running sum (RS, Gemma 2 only), refusal (Gemma 3 1B-IT). Add-ons ("repairs") are fitted on generic text only, no labels: lin = ridge of the error on x; rlin = random map of lin's norm (null); linxh = ridge on the reconstruction; clin = on active codes; zlin = on pre-activations (NOTE: algebraically == lin, a design flaw); thr<p> = thresholds scaled (decodes are broken at L13); gain/gaind/dgain/mgain = scalar/per-axis/matrix gains; var/fis/sens/wsens/rnd<k> = k-dim error subspaces with a linear predictor, o* = oracle projections.
dcapture = capture(addon) - capture(plain). closure = share of the gap removed.

## Where things are
- docs (READ FIRST): docs/FINDINGS_CATALOGUE.md (S/R/O ids, sections A..A6), docs/CLAIMS_LEDGER.md, docs/RESEARCH_STATE.md, docs/PAPER_PLAN.md, docs/WRAPUP_PLAN.md, docs/NEXT_BATCH{3,4,5,6}_PLAN.md
- analysis tables (CSV/MD) in repo: analysis/batch2_atlas (P20 Gemma 3 atlas, P22 refusal, P28 width x L0 grid; atlas_cells.csv has capture per cell, capture_sd per seed-set, gap_feat_A_errB_nldr), analysis/batch2_repair (P23-P26), analysis/batch3_mechanism (P30/P31/P33/P35 gain, switch, placebo, PCA, noise protocol, pair_level_shortfall.csv), analysis/batch3_repair2 (P27, P34, P36), analysis/batch4_partial, analysis/batch4_atlas2 (P21 Gemma 2 atlas, P42, G9/G10), analysis/batch4_train (P40), analysis/batch5_g3 (P50, P53 ladder + G10/G9), analysis/batch5_g2 (P51, P52, P54 ladder + G10)
- raw per-pair run results (parquet, per_pair.parquet per run dir; load with scripts/make_pilot.py helpers `mp.load_runs(Path)` from the repo's scripts/ dir on sys.path): SCRATCH=/tmp/claude-1002/-home-prakhar-dev-legend479-MILP-prism-sae-dark-matter/7a573450-dd0b-4788-b49e-ed5d9beb57d0/scratchpad/res/
    x3/results_server/pilot-x3-server/runs (P30,P31,P33,P35,PF,PG)  x4/results_server/pilot-x4-server/runs (P27,P34,P36,PD,PF)  x5n/results_server/pilot-x5-server/runs (P40,PF,PG)
    x6b/results_server/pilot-x6b-server/runs (P21,P42,PG)  x7/results_server/pilot-x7-server/runs (P50,P53,PF,PG)  x8b/results_server/pilot-x8b-server/runs (P51,P52,P54,PF,PG)
- gain probe tables: runs/PG/*/gain_probe.csv (columns gamma_whole, gamma_U, cos_U, length_U, atom_r2_k5, ...; group all/ctx/last) ; fidelity: runs/PF/*/fidelity.csv (ce_delta, fvu, gamma_generic, perturb_delta, shuffle_delta ...)
- scripts that produced the tables: scripts/make_atlas.py, make_repair.py, make_gain.py, make_train.py (read for definitions)

## Rules for every agent
1. Verify independently from the data; do not just repeat the docs. If a number in the docs does not reproduce, SAY SO prominently.
2. Report effect sizes with uncertainty (bootstrap over PAIRS or layer-block bootstrap with 3-layer blocks; effective n for depth profiles is ~ n/3). State n.
3. Look for confounds, alternative explanations, bugs, selection effects, circularity. Do not be agreeable.
4. Output: one markdown file, <= 150 lines, sections: Findings (numbered, each with the number, n, CI, file/column source), Inconsistencies / red flags, What would strengthen or overturn the paper's claims, Suggested experiments (max 5, concrete: task, layer, dictionary, add-on/condition, expected outcome that would distinguish hypotheses).
5. Finish within ~25 tool calls. Keep scripts small.
