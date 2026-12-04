# Batch-2 repair (exploratory, post hoc; scripts/make_repair.py)

closure = share of the feature-only gap removed (NaN when the base gap < 0.05); oracle = the true error projected on the subspace; sens / fis / var / rnd = the generic-text Fisher-weighted / Fisher / variance / random subspace with a linear predictor.

## P23: no complete run

## P27
24 cells; base gaps: add_chain L18 0.124, add_chain L18 0.097, entity_track L12 0.034, entity_track L12 0.034, people_cities L12 0.237, people_cities L12 0.211

- **H2 (decoder vs information)**
  - add_chain: clin -0.06, mlp1024 1.06, cmlp1024 0.03, lin 1.07, sens32 0.01 -> information problem (x holds more than the codes)
  - entity_track: clin nan, mlp1024 nan, cmlp1024 nan, lin nan, sens32 nan -> gap too small or missing
  - people_cities: clin -0.03, mlp1024 0.70, cmlp1024 -0.00, lin 0.70, sens32 0.02 -> information problem (x holds more than the codes)
- **H6 (stacking with KL+MSE fine-tuning)**
  - add_chain: klft closes 0.21, sens32 0.01, klft + sens32 0.22 -> klft absorbs it / no gain
  - people_cities: klft closes 0.11, sens32 0.02, klft + sens32 0.12 -> klft absorbs it / no gain

## P25: no complete run

## P26: no complete run

## P24: no complete run

## P34
200 cells; base gaps: entity_track L7 0.028, entity_track L13 0.135, entity_track L15 0.236, entity_track L17 0.122, entity_track L22 0.124, people_cities L7 0.218, people_cities L13 0.482, people_cities L15 0.622, people_cities L17 0.415, people_cities L22 0.093

- **H1 rule on P34** (k = 32; best of sens / fis / wsens vs var and the max upper CI over the five random draws; fail-closed on a missing CE cost): NO-GO (1 of 9 stable cells hold)
  - entity_track L7: gap too small
  - entity_track L13: passes 0 -> does not hold
  - entity_track L15: passes 1 -> holds
  - entity_track L17: passes 0 -> does not hold
  - entity_track L22: passes 0 -> does not hold
  - people_cities L7: passes 0 -> does not hold
  - people_cities L13: passes 0 -> does not hold
  - people_cities L15: passes 0 -> does not hold
  - people_cities L17: passes 0 -> does not hold
  - people_cities L22: passes 0 -> does not hold
  - SANITY k=d oracle entity_track L7: closure nan -> FAILED: the closure machinery is broken, distrust this experiment
  - SANITY k=d oracle entity_track L13: closure 1.00 -> ok
  - SANITY k=d oracle entity_track L15: closure 1.00 -> ok
  - SANITY k=d oracle entity_track L17: closure 1.00 -> ok
  - SANITY k=d oracle entity_track L22: closure 1.00 -> ok
  - SANITY k=d oracle people_cities L7: closure 1.00 -> ok
  - SANITY k=d oracle people_cities L13: closure 1.00 -> ok
  - SANITY k=d oracle people_cities L15: closure 1.00 -> ok
  - SANITY k=d oracle people_cities L17: closure 1.00 -> ok
  - SANITY k=d oracle people_cities L22: closure 1.00 -> ok
  - gain entity_track L13: closure -0.05, dcapture -0.02
  - gain entity_track L15: closure -0.08, dcapture -0.02
  - gain entity_track L17: closure -0.23, dcapture -0.02
  - gain entity_track L22: closure -0.19, dcapture -0.02
  - gain entity_track L7: closure nan, dcapture -0.02
  - gain people_cities L13: closure -0.02, dcapture -0.01
  - gain people_cities L15: closure -0.02, dcapture -0.02
  - gain people_cities L17: closure -0.05, dcapture -0.02
  - gain people_cities L22: closure -0.24, dcapture -0.02
  - gain people_cities L7: closure -0.05, dcapture -0.02

  closure (predicted) by kind:
  ```
  kind                     fis   rnd  sens   var  wsens
  task          layer k                                
  entity_track  13    8   0.01   NaN   NaN   NaN  -0.00
                      32  0.06  0.02 -0.01  0.00  -0.01
                15    8   0.04   NaN   NaN   NaN   0.00
                      32  0.14  0.02 -0.00  0.01   0.01
                17    8   0.01   NaN   NaN   NaN  -0.01
                      32  0.05  0.05 -0.04  0.02  -0.01
                22    8   0.01   NaN   NaN   NaN  -0.01
                      32  0.05  0.11  0.03  0.10   0.02
  people_cities 7     8  -0.00   NaN   NaN   NaN  -0.00
                      32  0.01  0.02  0.00  0.00  -0.00
                13    8   0.01   NaN   NaN   NaN   0.00
                      32  0.04  0.01  0.01  0.01   0.01
                15    8   0.01   NaN   NaN   NaN   0.00
                      32  0.05  0.01  0.01  0.00   0.01
                17    8   0.00   NaN   NaN   NaN   0.00
                      32  0.02  0.03  0.00  0.02   0.01
                22    8   0.01   NaN   NaN   NaN  -0.00
                      32  0.04  0.12  0.02  0.17   0.06
  ```

## P36
60 cells; base gaps: add_chain L18 0.124, entity_track L12 0.034, people_cities L12 0.237

- **H1 rule on P36** (k = 32; best of sens / fis / wsens vs var and the max upper CI over the five random draws; fail-closed on a missing CE cost): NO-GO (0 of 2 stable cells hold)
  - add_chain L18: passes 0 -> does not hold
  - entity_track L12: gap too small
  - people_cities L12: passes 0 -> does not hold
  - SANITY k=d oracle add_chain L18: closure 1.00 -> ok
  - SANITY k=d oracle entity_track L12: closure nan -> FAILED: the closure machinery is broken, distrust this experiment
  - SANITY k=d oracle people_cities L12: closure 1.00 -> ok
  - gain add_chain L18: closure 0.01, dcapture +0.00
  - gain entity_track L12: closure nan, dcapture +0.00
  - gain people_cities L12: closure 0.00, dcapture +0.00

  closure (predicted) by kind:
  ```
  kind                     fis   rnd  sens   var  wsens
  task          layer k                                
  add_chain     18    8   0.00   NaN   NaN   NaN  -0.01
                      32  0.01  0.03  0.01  0.03   0.01
  people_cities 12    8   0.00   NaN   NaN   NaN   0.00
                      32  0.03  0.01  0.02  0.00   0.02
  ```

