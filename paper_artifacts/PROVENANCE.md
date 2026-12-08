# Provenance: which experiment came from which run

Results branches (all pushed by the run boxes); analysis tables are in `../analysis/<dir>`; figures use only `tables/`. Run hashes include the code commit; stage-1/2 caches are node-local.

| experiment | what | model | results branch | analysis dir |
|---|---|---|---|---|
| P20, P22, P28 | depth atlas (small / big L0), refusal atlas, width x L0 grid | Gemma 3 1B / 1B-IT | results/b2-x1-server-run-20261126-b2a2 | analysis/batch2_atlas |
| P23-P26 | label-free sensitivity-subspace repair (H1 NO-GO) | Gemma 2 / Gemma 3 | results/b2-x2-server-run-20261126-b2r2-5-g4937efa | analysis/batch2_repair |
| P30, P31, P33, P35 (+ gain probes, noise protocol, PCA) | position-resolved capture, gain add-ons, PCA baseline, gain at all 26 layers | Gemma 3 1B | results/b2-x3-server-run-b3m-2 | analysis/batch3_mechanism |
| P27, P34, P36 (+ fine-tunes, noise protocol) | decoder vs information, repair v2 with oracle k-curve, lin | Gemma 2 / Gemma 3 | results/b2-x4-server-run-b3r-1-2-gb5de8a0 | analysis/batch3_repair2 |
| P40 (+ 24 fine-tunes) | KL+MSE, MSE-only, difference-loss fine-tunes | Gemma 2 2B | results/b2-x5-server-run-b4t-3-1-g4a2bf1a | analysis/batch4_train |
| P42, P21 (+ gain probes) | gain atlas, Gemma 2 depth atlas | Gemma 2 2B | results/b2-x8b-server-run-b5boxp-1 (pilot-x6b) | analysis/batch4_atlas2 |
| P50, P53 | information ladder | Gemma 3 1B / 1B-IT | results/b2-x7-server-run-b5g3-2-1-g0b63ff9 | analysis/batch5_g3 |
| P51, P52, P54 | information ladder (Gemma 2; dense Gemma 3; 65k Gemma 2) | | results/b2-x8b-server-run-b5boxp-1 (pilot-x8b) | analysis/batch5_g2 |
| P60-P63 (final box) | oracle scaling, estimators, lin controls incl. slin / plin / rank curve | Gemma 3 / Gemma 2 | results/b2-x9-server-run-b6-1 | analysis/batch6_final |

Method (all experiments): DAS v2 (kl objective, rank 8, 3 independent seeds, held-out validity), 300 train / 150 test pairs per cell (object tracking 450), random-subspace nulls, pair bootstrap; add-ons fitted on generic text (pile10k) only, no labels. Code: `harness/`, analysis scripts `scripts/make_atlas.py`, `make_repair.py`, `make_gain.py`, `make_train.py`, `export_paper_tables.py`, `make_figures.py`. Tests: `pytest tests` (416 passed).
