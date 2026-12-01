# Batch-2 repair (exploratory, post hoc; scripts/make_repair.py)

closure = share of the feature-only gap removed (NaN when the base gap < 0.05); oracle = the true error projected on the subspace; sens / fis / var / rnd = the generic-text Fisher-weighted / Fisher / variance / random subspace with a linear predictor.

## P23
102 cells; base gaps: add_chain L18 0.124, entity_track L12 0.034, people_cities L12 0.237

- **H1 rule on P23** (k = 2, 8, 32): NO-GO (0 of 2 stable cells hold)
  - add_chain L18: passes at 0 k -> does not hold
  - entity_track L12: gap too small
  - people_cities L12: passes at 0 k -> does not hold

  closure (predicted) by kind:
  ```
  kind                     fis   rnd  sens   var
  task          layer k                         
  add_chain     18    2  -0.00 -0.00 -0.01 -0.00
                      8   0.00  0.00 -0.01  0.00
                      32  0.01  0.02  0.01  0.03
  people_cities 12    2  -0.00 -0.00 -0.00  0.00
                      8   0.00  0.00  0.00  0.00
                      32  0.03  0.01  0.02  0.00
  ```
  closure (oracle projection of the true error) by kind:
  ```
  kind                     fis   rnd  sens   var
  task          layer k                         
  add_chain     18    2   0.00 -0.01 -0.01 -0.00
                      8   0.00 -0.01 -0.01  0.01
                      32  0.01  0.01  0.02  0.01
  people_cities 12    2   0.00 -0.00 -0.00 -0.00
                      8   0.01  0.00  0.00 -0.00
                      32  0.06  0.01  0.03  0.01
  ```

## P27: no complete run

## P25
60 cells; base gaps: add_chain L6 0.007, add_chain L12 0.056, add_chain L18 0.124, add_chain L24 -0.026, entity_track L6 0.007, entity_track L12 0.034, entity_track L18 0.093, entity_track L24 -0.036, people_cities L6 0.098, people_cities L12 0.237, people_cities L18 0.357, people_cities L24 0.448

- **H1 rule on P25** (k = 32): NO-GO (0 of 7 stable cells hold)
  - add_chain L6: gap too small
  - add_chain L12: passes at 0 k -> does not hold
  - add_chain L18: passes at 0 k -> does not hold
  - add_chain L24: gap too small
  - entity_track L6: gap too small
  - entity_track L12: gap too small
  - entity_track L18: passes at 0 k -> does not hold
  - entity_track L24: gap too small
  - people_cities L6: passes at 0 k -> does not hold
  - people_cities L12: passes at 0 k -> does not hold
  - people_cities L18: passes at 0 k -> does not hold
  - people_cities L24: passes at 0 k -> does not hold

  closure (predicted) by kind:
  ```
  kind                     rnd  sens   var
  task          layer k                   
  add_chain     12    32  0.02 -0.03  0.02
                18    32  0.02  0.01  0.03
  entity_track  18    32  0.03  0.02  0.03
  people_cities 6     32  0.02  0.02  0.01
                12    32  0.01  0.02  0.00
                18    32  0.01  0.00  0.01
                24    32  0.01  0.00  0.01
  ```
  closure (oracle projection of the true error) by kind:
  ```
  kind                    sens
  task          layer k       
  add_chain     12    32  0.05
                18    32  0.02
  entity_track  18    32  0.03
  people_cities 6     32  0.03
                12    32  0.03
                18    32  0.00
                24    32  0.00
  ```

## P26
60 cells; base gaps: entity_track L13 0.117, entity_track L17 0.089, ioi_control L13 0.137, ioi_control L17 0.320, people_cities L13 0.333, people_cities L17 0.294

- **H1 rule on P26** (k = 8, 32): NO-GO (0 of 6 stable cells hold)
  - entity_track L13: passes at 0 k -> does not hold
  - entity_track L17: passes at 0 k -> does not hold
  - ioi_control L13: passes at 0 k -> does not hold
  - ioi_control L17: passes at 0 k -> does not hold
  - people_cities L13: passes at 0 k -> does not hold
  - people_cities L17: passes at 0 k -> does not hold

  closure (predicted) by kind:
  ```
  kind                     rnd  sens   var
  task          layer k                   
  entity_track  13    8   0.01  0.01  0.01
                      32  0.02  0.00  0.00
                17    8   0.00 -0.02  0.01
                      32  0.03 -0.06  0.02
  ioi_control   13    8   0.01  0.04  0.01
                      32  0.01  0.04  0.03
                17    8   0.01  0.01  0.01
                      32  0.02  0.02  0.01
  people_cities 13    8   0.00  0.00  0.00
                      32  0.01  0.00  0.00
                17    8   0.01 -0.00  0.01
                      32  0.02 -0.00  0.03
  ```
  closure (oracle projection of the true error) by kind:
  ```
  kind                    sens
  task          layer k       
  entity_track  13    8   0.01
                      32 -0.00
                17    8  -0.01
                      32 -0.04
  ioi_control   13    8   0.11
                      32  0.12
                17    8  -0.03
                      32 -0.03
  people_cities 13    8   0.00
                      32  0.02
                17    8   0.01
                      32  0.02
  ```

## P24
30 cells; base gaps: add_chain L18 0.113, entity_track L12 0.039, people_cities L12 0.134

- **H1 rule on P24** (k = 8, 32): NO-GO (0 of 2 stable cells hold)
  - add_chain L18: passes at 0 k -> does not hold
  - entity_track L12: gap too small
  - people_cities L12: passes at 0 k -> does not hold

  closure (predicted) by kind:
  ```
  kind                     rnd  sens   var
  task          layer k                   
  add_chain     18    8   0.01  0.01  0.02
                      32  0.02  0.02  0.04
  people_cities 12    8   0.00  0.00  0.00
                      32  0.01  0.02  0.01
  ```
  closure (oracle projection of the true error) by kind:
  ```
  kind                    sens
  task          layer k       
  add_chain     18    8  -0.00
                      32  0.04
  people_cities 12    8   0.01
                      32  0.04
  ```

## P34: no complete run

## P36: no complete run

