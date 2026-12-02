# Batch-3 mechanism (exploratory, post hoc; scripts/make_gain.py)

## G1 position-resolved capture (Gemma 3 1B, small L0)

```
       capture_all                           capture_last                            capture_ctx                          
task  entity_track ioi_control people_cities entity_track ioi_control people_cities entity_track ioi_control people_cities
layer                                                                                                                     
3             0.94        0.98          0.93         0.59        0.51          1.84         0.94        0.98          0.93
7             0.91        0.86          0.78         1.04       -0.49         -0.09         0.91        0.86          0.78
9             0.77        0.69          0.65         0.87        0.44          1.50         0.77        0.69          0.65
11            0.62        0.71          0.46        -0.14        0.50          0.23         0.62        0.70          0.46
12            0.60        0.64          0.53        -0.23        0.82         -0.25         0.60        0.47          0.53
13            0.51        0.46          0.46         1.27        0.63          0.08         0.51        0.32          0.47
14            0.44        0.91          0.49         0.54        1.10          0.15         0.44        0.29          0.49
15            0.37        0.78          0.39         0.43        0.83          0.17         0.37        0.53          0.39
16            0.88        0.82          0.56         0.28        0.88          0.28         0.89        0.44          0.56
17            0.84        0.53          0.58         0.81        0.52          0.59         0.85        0.40          0.30
18            0.89        0.74          0.74         0.89        0.76          0.75        -3.74        0.39         -9.29
20            0.83        0.72          0.79         0.83        0.73          0.79         0.61        0.50          0.21
22            0.80        0.81          0.86         0.80        0.81          0.86         0.58        0.56          0.47
```

## G2 scalar-gain add-ons (Gemma 3 1B)

- **gain, big L0**: NO-GO (0 of 3 tasks reach the bar, 2 below 0.75)
- **gain, small L0**: NO-GO (0 of 3 tasks reach the bar, 3 below 0.75)
- **gaind, big L0**: NO-GO (0 of 3 tasks reach the bar, 2 below 0.75)
- **gaind, small L0**: NO-GO (0 of 3 tasks reach the bar, 3 below 0.75)

capture by add-on and L0:
```
kind2                base       dgain  gain       gaind       mgain
base                  big small small   big small   big small small
task          layer                                                
entity_track  7      0.88  0.91   NaN  0.86  0.90  0.86  0.90   NaN
              9      0.87  0.77   NaN  0.84  0.75  0.84  0.75   NaN
              11     0.77  0.62  0.57  0.75  0.60  0.75  0.60  0.53
              13     0.73  0.51  0.45  0.70  0.49  0.70  0.49  0.43
              14     0.57  0.44   NaN  0.53  0.42  0.53  0.42   NaN
              15     0.49  0.37  0.32  0.45  0.35  0.45  0.35  0.32
              17     0.83  0.84  0.80  0.80  0.82  0.80  0.82  0.80
              20     0.91  0.83   NaN  0.87  0.81  0.87  0.81   NaN
              22     0.84  0.80   NaN  0.80  0.78  0.80  0.78   NaN
ioi_control   7      0.94  0.86   NaN  0.93  0.85  0.93  0.85   NaN
              9      0.88  0.69   NaN  0.86  0.67  0.86  0.67   NaN
              11     0.77  0.71  0.65  0.75  0.69  0.75  0.69  0.65
              13     0.75  0.46  0.41  0.72  0.44  0.72  0.44  0.39
              14     1.07  0.91   NaN  1.04  0.89  1.04  0.89   NaN
              15     0.97  0.78  0.73  0.93  0.75  0.93  0.75  0.69
              17     0.80  0.53  0.50  0.77  0.51  0.77  0.51  0.49
              20     0.89  0.72   NaN  0.86  0.70  0.86  0.70   NaN
              22     0.99  0.81   NaN  0.94  0.79  0.94  0.78   NaN
people_cities 7      0.81  0.78   NaN  0.79  0.76  0.79  0.76   NaN
              9      0.74  0.65   NaN  0.71  0.64  0.71  0.64   NaN
              11     0.63  0.46  0.42  0.61  0.45  0.61  0.45  0.40
              13     0.63  0.46  0.42  0.61  0.45  0.61  0.45  0.40
              14     0.64  0.49   NaN  0.60  0.47  0.60  0.47   NaN
              15     0.61  0.39  0.34  0.57  0.37  0.57  0.37  0.33
              17     0.77  0.58  0.56  0.73  0.56  0.73  0.56  0.53
              20     1.00  0.79   NaN  0.96  0.77  0.96  0.77   NaN
              22     0.98  0.86   NaN  0.93  0.83  0.93  0.83   NaN
```

- **G7 structure of the correction** (layers (11, 13, 15, 17), small L0, mean capture): base 0.56, gain 0.54, dgain 0.51, mgain 0.50 -> the scalar suffices

CE cost of the add-on (d_ce_delta, held-out text; < 0 = lowers the splice cost):
```
       mean   min   max
addon                  
dgain  0.00  0.00  0.01
gain  -0.00 -0.00  0.00
gaind -0.00 -0.00  0.00
mgain  0.03  0.02  0.04
```

## G2b capture with and without the scalar gain over the whole depth (small L0, mean over tasks; P31 + P35)

```
v      base  gain  delta
layer                   
0      1.00  0.99  -0.00
1      0.98  0.98  -0.00
2      0.97  0.97  -0.01
3      0.95  0.94  -0.01
4      0.91  0.90  -0.01
5      0.88  0.87  -0.01
6      0.87  0.85  -0.01
7      0.85  0.84  -0.01
8      0.76  0.75  -0.01
9      0.70  0.69  -0.02
10     0.68  0.66  -0.02
11     0.60  0.58  -0.01
12     0.59  0.57  -0.01
13     0.48  0.46  -0.02
14     0.61  0.59  -0.02
15     0.51  0.49  -0.02
16     0.75  0.73  -0.03
17     0.65  0.63  -0.02
18     0.79  0.77  -0.02
19     0.83  0.81  -0.02
20     0.78  0.76  -0.02
21     0.78  0.76  -0.02
22     0.82  0.80  -0.02
23     0.85  0.82  -0.02
24     0.83  0.81  -0.02
25     0.80  0.78  -0.02
```

## G6 where the reconstruction loses the size of a difference (P30; gamma = <dxh, dx>/|dx|^2, mean over tasks)

```
       gamma_whole  gamma_both  gamma_switch  gamma_nothr  n_both  n_switch  switch_energy_share
layer                                                                                           
3             0.92        0.06          0.86         1.60   14.26      4.90                 0.94
7             0.86        0.08          0.79         1.36   16.15      5.16                 0.88
9             0.77        0.07          0.70         1.47   16.41      5.91                 0.90
11            0.67        0.08          0.58         1.46   17.15      6.50                 0.87
12            0.65        0.05          0.60         1.40   17.41      6.23                 0.90
13            0.61        0.05          0.56         1.47   16.90      6.01                 0.92
14            0.66        0.06          0.60         1.64   17.62      6.09                 0.92
15            0.66        0.05          0.61         1.67   17.54      5.70                 0.92
16            0.70        0.04          0.66         1.60   15.36      4.86                 0.95
17            0.71        0.04          0.67         1.36   15.91      5.09                 0.94
18            0.74        0.03          0.71         1.42   15.23      5.98                 0.95
20            0.69        0.04          0.65         1.36   14.89      5.38                 0.95
22            0.69        0.05          0.65         1.51   15.91      5.41                 0.94
```

- dead-zone share at the dip layers: removing the JumpReLU threshold recovers 2.55 of the missing gain -> the DEAD ZONE (thresholding) drives the deficit

## G6 where the reconstruction loses the size of a difference (P35; gamma = <dxh, dx>/|dx|^2, mean over tasks)

```
       gamma_whole  gamma_both  gamma_switch  gamma_nothr  n_both  n_switch  switch_energy_share
layer                                                                                           
0             0.99        0.01          0.98         2.10   10.38      7.49                 1.00
1             0.96        0.03          0.94         1.75   10.35      5.99                 1.00
2             0.94        0.03          0.91         1.66   12.75      5.87                 0.97
3             0.92        0.06          0.86         1.60   14.26      4.90                 0.94
4             0.88        0.05          0.83         1.55   14.23      4.53                 0.93
5             0.84        0.08          0.77         1.59   16.04      4.75                 0.88
6             0.82        0.09          0.74         1.54   15.44      4.86                 0.87
8             0.83        0.11          0.73         1.83   17.41      5.27                 0.83
10            0.70        0.05          0.66         1.32   15.09      7.07                 0.92
12            0.64        0.05          0.60         1.40   17.41      6.23                 0.90
16            0.69        0.04          0.66         1.60   15.36      4.86                 0.95
18            0.73        0.03          0.71         1.42   15.23      5.98                 0.95
19            0.71        0.04          0.69         1.38   16.01      5.75                 0.95
21            0.66        0.04          0.62         1.33   15.39      5.16                 0.94
23            0.64        0.04          0.61         1.57   15.09      5.05                 0.94
24            0.55        0.07          0.48         1.80   15.73      5.11                 0.91
25            0.54        0.07          0.48         1.42   16.06      5.22                 0.93
```

- dead-zone share at the dip layers: removing the JumpReLU threshold recovers 2.52 of the missing gain -> the DEAD ZONE (thresholding) drives the deficit

## G3 gain on real vs placebo differences (people-cities, all rows)

```
                                    gamma_whole_real  gamma_whole_placebo  diff  gamma_rand_mean_real  gamma_rand_mean_placebo          verdict
layer dict                                                                                                                                     
3     L3_gs2_1b_all_L3_16k_small                0.89                 0.89 -0.00                  0.88                     0.88          generic
7     L7_gs2_1b_all_L7_16k_small                0.80                 0.93  0.13                  0.81                     0.92  answer-specific
9     L9_gs2_1b_all_L9_16k_small                0.64                 0.69  0.05                  0.65                     0.70          generic
11    L11_gs2_1b_all_L11_16k_small              0.45                 0.46  0.01                  0.44                     0.45          generic
12    L12_gs2_1b_all_L12_16k_small              0.51                 0.54  0.04                  0.50                     0.53          generic
13    L13_gs2_1b_all_L13_16k_small              0.44                 0.46  0.02                  0.43                     0.46          generic
14    L14_gs2_1b_all_L14_16k_small              0.46                 0.56  0.10                  0.47                     0.57  answer-specific
15    L15_gs2_1b_all_L15_16k_small              0.38                 0.43  0.05                  0.39                     0.43          generic
16    L16_gs2_1b_all_L16_16k_small              0.49                 0.51  0.02                  0.49                     0.50          generic
17    L17_gs2_1b_all_L17_16k_small              0.55                 0.52 -0.04                  0.56                     0.51          generic
18    L18_gs2_1b_all_L18_16k_small              0.59                 0.44 -0.15                  0.60                     0.45          generic
20    L20_gs2_1b_all_L20_16k_small              0.52                 0.38 -0.14                  0.54                     0.39          generic
22    L22_gs2_1b_all_L22_16k_small              0.54                 0.38 -0.16                  0.54                     0.37          generic
```

11 of 13 cells generic (the placebo gain is within 0.07 of, or below, the real one)

## G4 PCA baseline

```
rank                 64.0   256.0
task          layer              
entity_track  7       0.18   0.90
              13      0.06   0.15
              15      0.04   0.13
              17      0.05   0.23
              22      0.04   0.25
ioi_control   7       0.26   0.89
              13      0.08   0.26
              15      0.18   0.37
              17      0.15   0.39
              22      0.04   0.23
people_cities 7       0.22   0.88
              13      0.08   0.17
              15      0.05   0.14
              17      0.05   0.28
              22      0.05   0.27
```

- rank 64: dip depth 0.05 (SAE 0.29) -> no PCA dip: the dip needs the sparse dictionary
- rank 256: dip depth 0.33 (SAE 0.29) -> the dip is a property of the residual stream

## G8 which fidelity metric predicts capture across depth? (Spearman over (layer, L0) with a 3-layer-block bootstrap CI)

```
                      n   rho    lo    hi
metric                                   
gamma_generic        48  0.07 -0.75  0.79
reldiff_generic      48 -0.02 -0.75  0.82
fvu                  48 -0.10 -0.81  0.68
ce_delta             48 -0.14 -0.79  0.74
eps_over_x           48  0.30 -0.36  0.91
splice_over_perturb  13 -0.58 -0.84 -0.07
gamma_generic_rand   48  0.08 -0.73  0.81
```

- the difference fidelity (gamma_generic: a label-free gain measured on held-out generic one-token-substitution pairs) is a **predictor** if its CI excludes 0 and |rho| beats FVU / CE delta by >= 0.2

## G5 noise protocol (Gemma 3 1B, small L0; ce_over_noise > 1 = the error is worse than norm-matched noise)

```
                              ce_delta  perturb_delta  ce_over_noise  shuffle_delta  perturb_half_delta  perturb_double_delta
dict                                                                                                                         
L3_gs2_1b_all_L3_16k_small        0.12           0.76           0.16           0.26                0.12                  2.15
L7_gs2_1b_all_L7_16k_small        0.13           0.19           0.68           0.25                0.03                  1.10
L9_gs2_1b_all_L9_16k_small        0.15           0.14           1.03           0.27                0.03                  0.87
L11_gs2_1b_all_L11_16k_small      0.19           0.22           0.88           0.37                0.04                  1.25
L12_gs2_1b_all_L12_16k_small      0.19           0.23           0.84           0.38                0.04                  1.34
L13_gs2_1b_all_L13_16k_small      0.22           0.29           0.75           0.41                0.06                  1.69
L14_gs2_1b_all_L14_16k_small      0.24           0.42           0.56           0.45                0.08                  2.40
L15_gs2_1b_all_L15_16k_small      0.25           0.58           0.43           0.50                0.10                  2.99
L16_gs2_1b_all_L16_16k_small      0.23           0.57           0.41           0.47                0.10                  2.60
L17_gs2_1b_all_L17_16k_small      0.21           0.57           0.37           0.42                0.12                  2.43
L18_gs2_1b_all_L18_16k_small      0.23           0.61           0.37           0.43                0.14                  2.35
L20_gs2_1b_all_L20_16k_small      0.28           0.75           0.37           0.54                0.16                  2.74
L22_gs2_1b_all_L22_16k_small      0.32           0.84           0.38           0.62                0.18                  3.25
```

