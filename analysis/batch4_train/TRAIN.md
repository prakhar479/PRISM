# Batch-4 training branch (exploratory, post hoc; scripts/make_train.py)

## capture of the rank-8 DAS subspace
```
fam                     gs                        klft        klftd1        klftd10        klftd3        klftd3r         klftr         mseft        mseftd1       
var                  dgain   gain  mgain  plain   gain  plain   gain  plain    gain  plain   gain  plain    gain  plain   gain  plain   gain  plain    gain  plain
task          layer                                                                                                                                               
add_chain     18     0.719  0.720  0.714  0.718  0.728  0.745  0.720  0.649   0.704  0.549  0.716  0.592   0.700  0.575  0.730  0.746  0.730  0.728   0.654  0.596
entity_track  12     0.755  0.756  0.730  0.754  0.752  0.773  0.697  0.606   0.648  0.442  0.661  0.501   0.661  0.500  0.751  0.771  0.755  0.751   0.619  0.544
              18     0.797  0.797  0.786  0.796  0.826  0.844  0.819  0.741   0.806  0.635  0.823  0.687   0.824  0.686  0.821  0.839  0.799  0.796   0.726  0.666
people_cities 12     0.697  0.698  0.681  0.697  0.716  0.731  0.691  0.628   0.611  0.478  0.659  0.551   0.661  0.552  0.717  0.732  0.699  0.696   0.611  0.560
              18     0.678  0.679  0.669  0.678  0.713  0.726  0.670  0.615   0.597  0.487  0.632  0.542   0.636  0.544  0.708  0.722  0.674  0.672   0.577  0.536
              24     0.605  0.605  0.589  0.601  0.809  0.817  0.695  0.628   0.425  0.350  0.547  0.467   0.533  0.454  0.819  0.828  0.605  0.603   0.407  0.379
```

## feature-only gap NLDR(full) - NLDR(feat_A_errB)
```
fam                     gs                        klft        klftd1        klftd10        klftd3        klftd3r         klftr         mseft        mseftd1       
var                  dgain   gain  mgain  plain   gain  plain   gain  plain    gain  plain   gain  plain    gain  plain   gain  plain   gain  plain    gain  plain
task          layer                                                                                                                                               
add_chain     18     0.123  0.123  0.123  0.124  0.106  0.097  0.129  0.170   0.155  0.258  0.138  0.215   0.149  0.228  0.118  0.109  0.113  0.115   0.184  0.220
entity_track  12     0.034  0.034  0.038  0.034  0.038  0.034  0.034  0.052   0.040  0.085  0.037  0.072   0.036  0.071  0.036  0.032  0.036  0.037   0.048  0.064
              18     0.093  0.092  0.099  0.093  0.085  0.070  0.077  0.135   0.064  0.194  0.065  0.167   0.064  0.167  0.080  0.065  0.091  0.093   0.120  0.169
people_cities 12     0.237  0.237  0.242  0.237  0.220  0.211  0.221  0.263   0.283  0.390  0.240  0.320   0.241  0.322  0.217  0.208  0.236  0.238   0.290  0.327
              18     0.358  0.356  0.365  0.357  0.316  0.305  0.365  0.409   0.445  0.535  0.407  0.482   0.407  0.481  0.318  0.306  0.359  0.361   0.465  0.499
              24     0.445  0.445  0.459  0.448  0.242  0.233  0.354  0.421   0.618  0.685  0.499  0.574   0.512  0.585  0.230  0.221  0.443  0.445   0.626  0.653
```

## held-out CE delta (nats)
```
fam                     gs                        klft        klftd1        klftd10        klftd3        klftd3r         klftr         mseft        mseftd1       
var                  dgain   gain  mgain  plain   gain  plain   gain  plain    gain  plain   gain  plain    gain  plain   gain  plain   gain  plain    gain  plain
task          layer                                                                                                                                               
add_chain     18     0.171  0.172  0.172  0.172  0.126  0.126  0.163  0.161   0.268  0.271  0.208  0.203   0.208  0.204  0.124  0.124  0.163  0.164   0.238  0.249
entity_track  12     0.116  0.116  0.112  0.117  0.085  0.085  0.108  0.105   0.172  0.165  0.136  0.130   0.133  0.126  0.083  0.083  0.107  0.107   0.166  0.171
              18     0.171  0.172  0.172  0.172  0.126  0.126  0.163  0.161   0.268  0.271  0.208  0.203   0.208  0.204  0.124  0.124  0.163  0.164   0.238  0.249
people_cities 12     0.116  0.116  0.112  0.117  0.085  0.085  0.108  0.105   0.172  0.165  0.136  0.130   0.133  0.126  0.083  0.083  0.107  0.107   0.166  0.171
              18     0.171  0.172  0.172  0.172  0.126  0.126  0.163  0.161   0.268  0.271  0.208  0.203   0.208  0.204  0.124  0.124  0.163  0.164   0.238  0.249
              24     0.340  0.339  0.343  0.340  0.234  0.233  0.308  0.308   0.471  0.476  0.379  0.380   0.378  0.378  0.233  0.233  0.329  0.330   0.481  0.498
```

## Verdicts
- **T1** KL matters beyond extra training (klft - mseft >= 0.10): NO (1 of 5 cells; effect bar 0.10, training-seed floor 0.002)
- **T2** the difference loss helps (capture +0.10, gap -0.05, CE <= +0.02, vs klft): NO (0 of 5 cells; effect bar 0.10, training-seed floor 0.002)
- **T3** training subsumes the gain (|gain effect on the best difference dictionary| <= 0.05): NO (0 of 5 cells; effect bar 0.10, training-seed floor 0.002)
- **T4** the gain still helps the published recipe (klft + gain >= +0.10): NO (0 of 5 cells; effect bar 0.10, training-seed floor 0.002)

## Fine-tunes (held-out CE delta before / after)
```
             name           mode  diff_coef  ce_before  ce_after  steps
  klftd3r_L18_16k           klft        3.0      0.171     0.204   1500
    mseft_L24_16k          mseft        0.0      0.340     0.330   1500
  klftd3r_L24_16k           klft        3.0      0.340     0.378   1500
   klftd1_L12_16k           klft        1.0      0.116     0.105   1500
   klftd3_L12_16k           klft        3.0      0.116     0.130   1500
     klft_L18_16k           klft        0.0      0.171     0.126   1500
   klftd1_L24_16k           klft        1.0      0.340     0.308   1500
  klftd3r_L12_16k           klft        3.0      0.116     0.127   1500
  klftd10_L12_16k           klft       10.0      0.116     0.165   1500
  klftd10_L18_16k           klft       10.0      0.171     0.271   1500
  mseftd1_L24_16k          mseft        1.0      0.340     0.498   1500
frozendec_L19_16k frozen_decoder        0.0      7.275     5.372   4500
frozendec_L12_16k frozen_decoder        0.0      7.618     4.926   4500
   klftd1_L18_16k           klft        1.0      0.171     0.160   1500
    klftr_L18_16k           klft        0.0      0.171     0.124   1500
   klftd3_L18_16k           klft        3.0      0.171     0.204   1500
    klftr_L24_16k           klft        0.0      0.340     0.233   1500
    mseft_L12_16k          mseft        0.0      0.116     0.107   1500
     klft_L12_16k           klft        0.0      0.116     0.085   1500
  mseftd1_L12_16k          mseft        1.0      0.116     0.171   1500
   klftd3_L24_16k           klft        3.0      0.340     0.380   1500
    klftr_L12_16k           klft        0.0      0.116     0.083   1500
  klftd10_L24_16k           klft       10.0      0.340     0.476   1500
     klft_L24_16k           klft        0.0      0.340     0.233   1500
  mseftd1_L18_16k          mseft        1.0      0.171     0.249   1500
    mseft_L18_16k          mseft        0.0      0.171     0.164   1500
```

