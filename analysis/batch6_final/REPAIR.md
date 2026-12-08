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

## P51: no complete run

## P52: no complete run

## P53: no complete run

## P54: no complete run

## P62
81 cells; base gaps: entity_track L13 0.135, entity_track L15 0.238, entity_track L17 0.121, ioi_control L13 0.326, ioi_control L15 0.224, ioi_control L17 0.454, people_cities L13 0.482, people_cities L15 0.627, people_cities L17 0.419

- **Information ladder on P62** (verdicts per (task, layer, dictionary): X = information in x, Z = sub-threshold pre-activations, C = calibration, none): {'Z': 8, 'X': 1}

  capture change (dcapture) by add-on:
  ```
                       d_lin  d_rlin  d_plin  d_linr4  d_linr16  d_linr64  d_linr256  d_linxh  d_zlin  d_clin  d_slin  d_thr0  d_thr50  d_thr75 verdict
  task          layer                                                                                                                                  
  entity_track  13      0.35    0.00   -0.00     0.00      0.01      0.04       0.10      NaN     NaN     NaN    0.38     NaN      NaN      NaN       Z
                15      0.45    0.01    0.00     0.01      0.02      0.04       0.14      NaN     NaN     NaN    0.52     NaN      NaN      NaN       Z
                17      0.25   -0.01    0.00     0.00      0.01      0.01       0.05      NaN     NaN     NaN    0.14     NaN      NaN      NaN       X
  ioi_control   13      0.52   -0.00    0.05     0.01      0.02      0.08       0.25      NaN     NaN     NaN    0.49     NaN      NaN      NaN       Z
                15      0.38    0.02    0.02     0.01      0.02      0.07       0.19      NaN     NaN     NaN    0.28     NaN      NaN      NaN       Z
                17      0.41    0.00    0.01     0.02      0.05      0.13       0.24      NaN     NaN     NaN    0.29     NaN      NaN      NaN       Z
  people_cities 13      0.33    0.01   -0.00     0.01      0.02      0.04       0.09      NaN     NaN     NaN    0.35     NaN      NaN      NaN       Z
                15      0.43   -0.01    0.00     0.01      0.02      0.04       0.15      NaN     NaN     NaN    0.49     NaN      NaN      NaN       Z
                17      0.40    0.01    0.01     0.00      0.01      0.03       0.12      NaN     NaN     NaN    0.27     NaN      NaN      NaN       Z
  ```

## P63
54 cells; base gaps: add_chain L12 0.055, add_chain L18 0.121, entity_track L12 0.034, entity_track L18 0.091, people_cities L12 0.240, people_cities L18 0.359

- **Information ladder on P63** (verdicts per (task, layer, dictionary): X = information in x, Z = sub-threshold pre-activations, C = calibration, none): {'Z': 4, 'none': 1, 'X': 1}

  capture change (dcapture) by add-on:
  ```
                       d_lin  d_rlin  d_plin  d_linr4  d_linr16  d_linr64  d_linr256  d_linxh  d_zlin  d_clin  d_slin  d_thr0  d_thr50  d_thr75 verdict
  task          layer                                                                                                                                  
  add_chain     12      0.12   -0.01   -0.01     -0.0      -0.0      0.00       0.02      NaN     NaN     NaN    0.09     NaN      NaN      NaN    none
                18      0.28   -0.01   -0.01      0.0       0.0      0.02       0.06      NaN     NaN     NaN    0.17     NaN      NaN      NaN       Z
  entity_track  12      0.32   -0.01   -0.00     -0.0       0.0      0.01       0.03      NaN     NaN     NaN    0.17     NaN      NaN      NaN       Z
                18      0.44    0.00   -0.00     -0.0       0.0      0.02       0.07      NaN     NaN     NaN    0.15     NaN      NaN      NaN       X
  people_cities 12      0.30   -0.00    0.00      0.0       0.0      0.01       0.03      NaN     NaN     NaN    0.18     NaN      NaN      NaN       Z
                18      0.32   -0.00    0.00      0.0       0.0      0.01       0.05      NaN     NaN     NaN    0.19     NaN      NaN      NaN       Z
  ```

