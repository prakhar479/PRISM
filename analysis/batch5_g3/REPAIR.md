# Batch-2 repair (exploratory, post hoc; scripts/make_repair.py)

closure = share of the feature-only gap removed (NaN when the base gap < 0.05); oracle = the true error projected on the subspace; sens / fis / var / rnd = the generic-text Fisher-weighted / Fisher / variance / random subspace with a linear predictor.

## P23: no complete run

## P27: no complete run

## P25: no complete run

## P26: no complete run

## P24: no complete run

## P34: no complete run

## P36: no complete run

## P50
216 cells; base gaps: entity_track L7 0.028, entity_track L9 0.054, entity_track L11 0.115, entity_track L13 0.135, entity_track L15 0.236, entity_track L17 0.122, entity_track L20 0.158, entity_track L22 0.124, ioi_control L7 0.060, ioi_control L9 0.095, ioi_control L11 0.176, ioi_control L13 0.324, ioi_control L15 0.225, ioi_control L17 0.454, ioi_control L20 0.215, ioi_control L22 0.154, people_cities L7 0.218, people_cities L9 0.294, people_cities L11 0.445, people_cities L13 0.482, people_cities L15 0.622, people_cities L17 0.415, people_cities L20 0.176, people_cities L22 0.093

- **Information ladder on P50** (verdicts per (task, layer, dictionary): X = information in x, Z = sub-threshold pre-activations, C = calibration, none): {'X': 23, 'none': 1}

  capture change (dcapture) by add-on:
  ```
                       d_lin  d_rlin  d_linxh  d_zlin  d_clin  d_slin  d_thr0  d_thr50  d_thr75 verdict
  task          layer                                                                                  
  entity_track  7       0.12   -0.00    -0.05    0.12   -0.03     NaN    0.33     0.15     0.14    none
                9       0.21    0.00    -0.07    0.22   -0.04     NaN    0.56     0.42     0.22       X
                11      0.31   -0.02    -0.09    0.32   -0.08     NaN    0.74     0.56     0.18       X
                13      0.35    0.01    -0.09    0.36   -0.09     NaN    0.75     0.55     0.18       X
                15      0.44   -0.00    -0.06    0.46   -0.05     NaN    0.83     0.57     0.23       X
                17      0.25   -0.01    -0.04    0.25   -0.03     NaN    0.39     0.11     0.06       X
                20      0.41    0.01    -0.07    0.43   -0.10     NaN    0.52     0.11     0.04       X
                22      0.44    0.01    -0.08    0.46   -0.13     NaN    0.64     0.09     0.02       X
  ioi_control   7       0.15   -0.01    -0.03    0.16   -0.02     NaN    0.18     0.14     0.18       X
                9       0.30    0.03    -0.05    0.31   -0.04     NaN    0.38     0.36     0.11       X
                11      0.31   -0.01    -0.05    0.32   -0.06     NaN    0.43     0.34     0.18       X
                13      0.52    0.00    -0.07    0.54   -0.07     NaN    0.81     0.67     0.26       X
                15      0.37    0.02    -0.09    0.38   -0.15     NaN    0.47     0.31     0.14       X
                17      0.41    0.00    -0.04    0.42   -0.05     NaN    0.53     0.28     0.10       X
                20      0.41   -0.01    -0.08    0.42   -0.15     NaN    0.66     0.33     0.14       X
                22      0.44    0.00    -0.11    0.46   -0.20     NaN    0.69     0.30     0.13       X
  people_cities 7       0.18   -0.01    -0.04    0.19   -0.04     NaN    0.64     0.38     0.19       X
                9       0.25    0.00    -0.05    0.26   -0.04     NaN    0.81     0.55     0.23       X
                11      0.34    0.00    -0.06    0.37   -0.07     NaN    0.95     0.65     0.25       X
                13      0.34    0.01    -0.06    0.36   -0.07     NaN    0.90     0.55     0.23       X
                15      0.42   -0.00    -0.05    0.45   -0.08     NaN    0.91     0.50     0.20       X
                17      0.39    0.02    -0.05    0.40   -0.09     NaN    0.88     0.43     0.17       X
                20      0.38    0.00    -0.08    0.39   -0.13     NaN    0.82     0.43     0.19       X
                22      0.42    0.01    -0.10    0.43   -0.16     NaN    1.02     0.41     0.14       X
  ```

## P51: no complete run

## P52: no complete run

## P53
28 cells; base gaps: refusal L7 0.234, refusal L12 0.337, refusal L16 0.073, refusal L22 0.116

- **Information ladder on P53** (verdicts per (task, layer, dictionary): X = information in x, Z = sub-threshold pre-activations, C = calibration, none): {'none': 2, 'X': 2}

  capture change (dcapture) by add-on:
  ```
                 d_lin  d_rlin  d_linxh  d_zlin  d_clin  d_slin  d_thr0  d_thr50  d_thr75 verdict
  task    layer                                                                                  
  refusal 7       0.11   -0.02    -0.04    0.11   -0.01     NaN     NaN     0.12      NaN    none
          12      0.53    0.03    -0.15    0.54   -0.03     NaN     NaN     0.48      NaN       X
          16      0.19   -0.02    -0.09    0.19   -0.09     NaN     NaN     0.12      NaN       X
          22      0.11   -0.05    -0.02    0.12   -0.09     NaN     NaN     0.06      NaN    none
  ```

## P54: no complete run

