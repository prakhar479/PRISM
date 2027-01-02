# Predictions for the extended sweep, and what happened

The predictions were written before the extended sweep was run; the plan, with the analyses fixed in advance, is in
`docs/EXTENDED_SWEEP_PLAN.md`. The outcomes were added afterwards. Errors are mean absolute differences between predicted and observed capture,
in points. "Rule" is the effective-step prediction `g(gamma_w) / g(1)`, which has no fitted parameter.

| | Prediction | Outcome | Verdict |
|---|---|---|---|
| E1 | On Gemma 2 9B the rule errs by less than 2 points, and less than the weighted gain alone | 2.6 (gain alone 10.2) | **Missed the 2-point limit**; beats the gain |
| E2 | On 9B it beats every fitted baseline by at least a factor of two | best baseline 10.3 | Held (about 4x) |
| E3 | FVU inside U beats plain FVU by a wide margin; the rule still beats it | FVU in U vs FVU: 7.0 vs 9.6 (three small models), 10.7 vs 13.8 (9B), 11.0 vs 11.2 (natural), 16.2 vs 15.9 (suite) | **Partly**: the rule wins everywhere, the wide margin does not hold generally |
| E4 | With latent sets chosen without gradients, the weighted gain predicts the share to within 6 points | 2.7-4.2 on the three small models; 8.4 (100 latents), 6.9 (20) on 9B | **Missed on 9B** |
| E5 | Reruns reproduce the earlier capture to within 2 points on average | Gemma 3 0.0, Gemma 2 1.6, Qwen3 0.3 | Held |
| E6 | On the 14-SAE suite the rule errs by less than 2 points and less than the gain | 1.2 (gain 12.6) | Held |
| E7 | With an untrained (PCA) subspace it errs by less than 2 points | 0.7-1.5 | Held |
| E8 | On natural sentences it errs by less than 3 points | 1.2 | Held |
| E9 | On answer probability it is less accurate than on logits, but closer than the gain | 1.7-4.8, gain alone 14-29 | Held |
| E10 | Per pair it is closer than one common ratio | closer in every set | Held |

## The 9B miss
The median 9B error is 0.9 points. Two of 30 settings dominate the mean: layer 9 with the sparser SAE, on IOI
(22 points) and on/off (18 points). Without them the mean is about 1.3. A reading made **after** seeing the result: in
both, the direct effect rises almost like a step, so a small error in the gain moves the prediction far, and the IOI
subspace also differs between its three fits. Both settings stay in every number above.
