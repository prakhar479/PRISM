# Batch 9 results (run-b9-1, results/b2-x13-server-run-b9-1): verdicts against the pre-set readings

Analysis: `analysis/batch9/x13.py` (G1, G2, C1, C2), `analysis/batch9/gain_matched.py` (G3-G5; deduplicated to each experiment's own probe run), outputs in `analysis/batch9/x13/`. All six configs (P72-P77) complete; toy grid (TY) reproduces the local grid (T1 not met: sparse median rise 0.010, 50% above 0.01).

| Reading | Verdict | Numbers |
|---|---|---|
| G1 depth: capture rises with L0, rise >= 0.10 at median L0 at >= 3/4 layers | **met** (3/4) | Spearman 1.00 at all four layers; rise 0.33 / 0.41 / 0.30 / **0.01** at layers 6 / 12 / 18 / 24 |
| G2 width: <0.9 in >=6/7, rise >=0.10 in >=5/7, spread <=0.05 | **met at 4k and 65k** | 7/7 and 6/7 below 0.9; rise 7/7; spread 0.038 / 0.018 |
| C1 calibration: in [0.85,1.15] at all p in >=80% of cells, error halved | **not met** | in band 20% (both readouts); error 0.315 -> 0.137 (input ridge, x2.3), 0.173 (scalar skip, x1.8); scalar skip overshoots (1.21 at p=1/2) |
| C2 flips: ratio in [0.8,1.2] in >=80% of cells with >=10% true flips | input ridge 77% (miss), scalar skip 80% (met, borderline), uncorrected 27% | median ratio 1.00 / 1.01 / 0.70 |
| G3 generic-gain matching: within 0.15 in >=70% of 30 cells | **not met** | 50% (Gemma 3 33%, Gemma 2 75%); error 0.304 -> 0.202 |
| G4 pair-gain matching | **not met** | 60%; error 0.168; overshoots at late layers (1.29, 1.22) |
| G5 gain predicts capture across dictionaries (Spearman >= 0.7) | Gemma Scope sweep met (0.72; 1.00 within layer); suite 0.69 borderline | n = 20, 28 |

Correction: an earlier run of gain_matched.py mixed in probe runs of earlier batches (138 rows for 30 cells); fixed, numbers above are the deduplicated ones.
