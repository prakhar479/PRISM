# Batch-3 mechanism (exploratory, post hoc; scripts/make_gain.py)

## G1: no complete P30 run

## G2: no complete P31 run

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

## G6 where the reconstruction loses the size of a difference (P42; gamma = <dxh, dx>/|dx|^2, mean over tasks)

```
       gamma_whole  gamma_both  gamma_switch  gamma_nothr  n_both  n_switch  switch_energy_share
layer                                                                                           
6             0.77        0.09          0.68         0.89   60.72     16.32                 0.88
10            0.66        0.10          0.56         0.89   64.13     27.48                 0.85
12            0.61        0.09          0.52         0.90   67.49     32.76                 0.85
14            0.60        0.11          0.49         0.90   86.44     37.81                 0.84
16            0.57        0.12          0.45         0.84   66.18     22.61                 0.83
18            0.66        0.10          0.56         0.85   51.56     16.36                 0.86
20            0.66        0.09          0.57         0.87   43.39     13.06                 0.86
22            0.62        0.09          0.53         0.87   43.24     12.55                 0.86
```

- dead-zone share at the dip layers: removing the JumpReLU threshold recovers 0.70 of the missing gain -> the DEAD ZONE (thresholding) drives the deficit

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

## G4: no complete P33 run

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

