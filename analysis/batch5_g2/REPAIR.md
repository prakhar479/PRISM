# Batch-2 repair (exploratory, post hoc; scripts/make_repair.py)

closure = share of the feature-only gap removed (NaN when the base gap < 0.05); oracle = the true error projected on the subspace; sens / fis / var / rnd = the generic-text Fisher-weighted / Fisher / variance / random subspace with a linear predictor.

## P23: no complete run

## P27: no complete run

## P25: no complete run

## P26: no complete run

## P24: no complete run

## P34: no complete run

## P36: no complete run

## P50: no complete run

## P51
108 cells; base gaps: add_chain L6 0.007, add_chain L12 0.056, add_chain L18 0.124, add_chain L24 -0.026, entity_track L6 0.007, entity_track L12 0.034, entity_track L18 0.093, entity_track L24 -0.036, people_cities L6 0.098, people_cities L12 0.237, people_cities L18 0.357, people_cities L24 0.448

- **Information ladder on P51** (verdicts per (task, layer, dictionary): X = information in x, Z = sub-threshold pre-activations, C = calibration, none): {'X': 10, 'none': 2}

  capture change (dcapture) by add-on:
  ```
                       d_lin  d_rlin  d_linxh  d_zlin  d_clin  d_slin  d_thr0  d_thr50  d_thr75 verdict
  task          layer                                                                                  
  add_chain     6       0.05    0.01    -0.00    0.05   -0.00     NaN    0.04     0.02     0.01    none
                12      0.13    0.00    -0.01    0.13   -0.00     NaN    0.12     0.08     0.04    none
                18      0.24   -0.01    -0.00    0.25    0.00     NaN    0.15     0.09     0.05       X
                24      0.28   -0.01    -0.00    0.29   -0.00     NaN    0.16     0.08     0.03       X
  entity_track  6       0.22   -0.01    -0.01    0.22   -0.01     NaN    0.14     0.07     0.03       X
                12      0.33   -0.01    -0.03    0.33   -0.04     NaN    0.23     0.13     0.06       X
                18      0.44    0.00    -0.01    0.44   -0.02     NaN    0.16     0.08     0.03       X
                24      0.45    0.00    -0.01    0.46   -0.03     NaN    0.09     0.02    -0.00       X
  people_cities 6       0.19   -0.00    -0.01    0.19   -0.01     NaN    0.10     0.07     0.03       X
                12      0.32   -0.00    -0.02    0.32   -0.02     NaN    0.23     0.14     0.07       X
                18      0.32   -0.00    -0.01    0.32   -0.01     NaN    0.19     0.10     0.05       X
                24      0.45   -0.00    -0.01    0.46   -0.02     NaN    0.23     0.12     0.06       X
  ```

## P52
84 cells; base gaps: entity_track L11 0.065, entity_track L13 0.074, entity_track L15 0.223, entity_track L17 0.116, ioi_control L11 0.133, ioi_control L13 0.222, ioi_control L15 0.092, ioi_control L17 0.366, people_cities L11 0.374, people_cities L13 0.349, people_cities L15 0.394, people_cities L17 0.298

- **Information ladder on P52** (verdicts per (task, layer, dictionary): X = information in x, Z = sub-threshold pre-activations, C = calibration, none): {'X': 10, 'none': 2}

  capture change (dcapture) by add-on:
  ```
                       d_lin  d_rlin  d_linxh  d_zlin  d_clin  d_slin  d_thr0  d_thr50  d_thr75 verdict
  task          layer                                                                                  
  entity_track  11      0.15   -0.02    -0.12    0.16   -0.10     NaN     NaN     0.09      NaN    none
                13      0.19   -0.01    -0.14    0.21   -0.13     NaN     NaN     0.11      NaN       X
                15      0.28    0.00    -0.10    0.30   -0.10     NaN     NaN     0.11      NaN       X
                17      0.15   -0.01    -0.06    0.15   -0.04     NaN     NaN     0.04      NaN    none
  ioi_control   11      0.19   -0.01    -0.07    0.20   -0.05     NaN     NaN     0.10      NaN       X
                13      0.28    0.00    -0.12    0.29   -0.11     NaN     NaN     0.11      NaN       X
                15      0.20    0.01    -0.12    0.21   -0.12     NaN     NaN     0.10      NaN       X
                17      0.22    0.00    -0.06    0.23   -0.06     NaN     NaN     0.05      NaN       X
  people_cities 11      0.20    0.00    -0.09    0.22   -0.10     NaN     NaN     0.15      NaN       X
                13      0.21   -0.00    -0.10    0.22   -0.11     NaN     NaN     0.12      NaN       X
                15      0.27    0.01    -0.10    0.29   -0.12     NaN     NaN     0.10      NaN       X
                17      0.23    0.02    -0.09    0.23   -0.12     NaN     NaN     0.10      NaN       X
  ```

## P53: no complete run

## P54
30 cells; base gaps: add_chain L12 0.068, add_chain L18 0.113, entity_track L12 0.039, entity_track L18 0.077, people_cities L12 0.134, people_cities L18 0.268

- **Information ladder on P54** (verdicts per (task, layer, dictionary): X = information in x, Z = sub-threshold pre-activations, C = calibration, none): {'X': 5, 'none': 1}

  capture change (dcapture) by add-on:
  ```
                       d_lin  d_rlin  d_linxh  d_zlin  d_clin  d_slin  d_thr0  d_thr50  d_thr75 verdict
  task          layer                                                                                  
  add_chain     12      0.13    0.00    -0.01     NaN     NaN     NaN     NaN     0.10      NaN    none
                18      0.18   -0.00    -0.00     NaN     NaN     NaN     NaN     0.07      NaN       X
  entity_track  12      0.28   -0.01    -0.03     NaN     NaN     NaN     NaN     0.20      NaN       X
                18      0.39    0.00    -0.01     NaN     NaN     NaN     NaN     0.09      NaN       X
  people_cities 12      0.25   -0.00    -0.02     NaN     NaN     NaN     NaN     0.14      NaN       X
                18      0.26   -0.00    -0.00     NaN     NaN     NaN     NaN     0.12      NaN       X
  ```

