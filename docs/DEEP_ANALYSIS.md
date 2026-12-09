# Deep analysis: what the PRISM results support, after the team review

Status 2026-12-08. Source: a ten-role review (PI, skeptic, statistician, mechanism, causal, miner, theorist, literature, applications, writer; three rounds; notes in `paper_artifacts/team/`).
Scope of every claim: Gemma Scope (Gemma 2 2B) and Gemma Scope 2 (Gemma 3 1B) JumpReLU residual SAEs, rank-8 DAS, tasks PC / OT / IOI (+ add_chain on Gemma 2; refusal descriptive).
The box-analysis script (`scripts/analyze_batch7.py`, tested on P62/P63 with placeholder arms only) is ready; this document will be revised when P64/P65 return.

## 1. The one-paragraph result
Replacing a residual stream by its SAE reconstruction removes a task's causal variable to a depth- and model-dependent extent. On Gemma 3 the capture of a rank-8 DAS subspace falls
from >=0.9 to 0.37-0.49 at L15 (sparser dictionary); the features-only write-back flips 2 % (PC) and 13 % (OT) as many pairs as the true one. No label-free fidelity statistic locates the loss.
The loss is information the encoder discards: a task-blind ridge from x restores a gain of +0.29, maps of the codes or the reconstruction do not (they hurt), the gain is pair-specific and spread over dimensions (rank k recovers ~(1-2)k/d).

## 2. What changed under adversarial review
| Earlier claim | Verdict | Why |
|---|---|---|
| "Information is in x" | dropped as a discovery | `lin` = x + [x_hat - L(x)] by construction; only the contrasts are informative |
| lin gain = deficit-specific | qualified | across 58 cells d_lin = 0.77 dFVU + 0.50 deficit + 0.01: about half is a generic un-shrink |
| plin = lin on another token | corrected | it applies lin's map to the difference of the row 37 positions earlier |
| "pure attenuation / aligned copy" | dropped | s* ~ 1/capture calibrates the readout (local linearity); pair-specific residual 1-corr^2 = 0.16 at the Gemma 3 dip vs 0.03 on Gemma 2 |
| "sub-threshold carrier" | qualified | slin has ~14x lin's parameters on Gemma 3; matched controls (mslin, near/far) are in the box |
| relu(-z) control | replaced | most z < 0, near-affine in x, so it repairs trivially; mirror band instead |
| "dip in all three tasks", "Gemma 2 has no dip" | dropped | IOI dips only at L13/L17 with the sparse dictionary; Gemma 2 declines gradually |
| T19 | rebuilt | rank-8 only: median s*.capture 0.998 / 1.015, r(s*,1/cap) 0.98 / 0.93 |

## 3. Claim register (solid)
R1 atlas (dip contrast 0.27 [0.09,0.37]; mediated share of DAS 0.5-0.7 reported with every capture); R2 behaviour loss larger than NLDR; R3 fidelity is not an out-of-block locator;
R4 the ladder as a contrast (lin +0.29 [0.25,0.33]; clin -0.07, linxh -0.05, rlin 0.000, plin <= 4 % of lin); R5 pair-specific repair (correlation rises in 15/15 cells);
R6 rank law (k/d)^p, p = 0.73 [0.62,0.90] Gemma 3 (n=9), 1.00 [0.94,1.12] Gemma 2 (n=6); R7 negatives (gains, label-free subspaces, KL fine-tuning, difference loss); R8 readout linearity (appendix).
Exact wording and the qualified / dropped lists: `paper_artifacts/team/r3/pi.md`.

## 4. Theory (theorist, r3)
Assumptions: JumpReLU code, small shift delta in U, locally Gaussian pre-activations, near-linear readout (exact identity needs Gaussian x).
Prop 1 dilution operator: E[J] = Cov(x_hat, x) Sigma^-1, so regressing x on x_hat has slope 1 and no gain on x_hat helps. Prop 2 jump law: per-feature gain Phi(u) + tau phi(u).
Prop 3 repairs: lin = x + [x_hat - L(x)]; a ridge on codes / reconstruction multiplies the along-U gain by (1+s) with s < 0 (winner's curse); rank-k recovers ~(k/d)^p.
Empirical, not derived: per-feature sigma, theta, share of U at u < 0, the Gemma 3 dip. Not explained: depth dependence of the dense encoder-decoder map (rho flat 0.47-0.57 while capture falls 1.0 -> 0.68), weak ranking of cells (Spearman 0.34).
Falsifiers: titration flat; mirror >= 0.6 slin AND random half >= 0.8 slin AND iso >= 0.8 lin; near ~ far; iso < 0.3 lin (dilution itself); a repair on x_hat or the codes that raises capture.
Predictions: titration rise capture(4) - capture(0.25) +0.10..+0.30 at the dip (P[>=0.2 at a single cell] ~ 35-40 %, P[mean over six >= 0.10] ~ 60 %); iso 0.6-1.0 of lin; mirror 0.1-0.3 of slin; near 1.5-3x far.

## 5. Decisive experiments and framing
Controls box (batch 7, `docs/NEXT_BATCH7_PLAN.md`): iso / isot, mslin, nrslin / fslin, true scaled write-back. Magnitude titration is deferred (needs `run.py` plumbing, ~0.5 GPU-h) and is the sharpest remaining test.
| Outcome | Rule | Title | Expected review (skeptic) |
|---|---|---|---|
| (a) controls favour us | d_lin - d_iso >= 0.15, slin >= 2 mslin, near >= 1.5 far | What the Threshold Throws Away | ~7/6/8 |
| (b) mirror ~ slin | mslin >= 0.5 slin or near ~ far | Fidelity Is Not Faithfulness | ~5/5/6 (measurement paper) |
| (c) iso >= lin | d_iso >= 0.8 d_lin | Sparse Autoencoders Shrink the Causal Variables They Keep | ~4/5/6 unless reframed as a shrinkage law with the Gemma 3 pair-specific residual as exception |
(b) acts on the carrier claim, (c) on the ladder claim; both can apply. Rule 3 (true scaled write-back) only selects Q1's wording.

## 6. Weak points no control fixes (state them)
One dictionary family per model (model, recipe and L0 confounded); DAS is a partial mediator (0.5-0.7); depth statistics rest on 6-13 effective layers (descriptive); repairs are not sparse dictionaries and no downstream use is shown (cite skip transcoders);
~438 add-on cells analysed post hoc (primary contrasts declared, Bonferroni); the 96-d toy is a predictive model, not an empirical surprise; two small models. Not yet done: second dictionary family, downstream demo, larger model.

## 7. Open items
Statistician (done): `scripts/analyze_batch7.py` computes C1 (lin-iso >= 0.15), C2a (slin - 2 mslin), C2b (near - 1.5 far), C3 (true write-back at p = capture; UNTESTABLE if the grid lacks p below capture) with layer-cluster 98.75 % CIs; MDD ~0.10 (Gemma 3), 0.12 (Gemma 2), only 3+2 layers; the two-part regression is descriptive and needs pooling with P50-P54 lin cells; the density-matched check comes from threshold_stats. Causal: mediated share / flip capture columns in T01 (E3). PI + skeptic: rule-3 script against P60 with fixed clean-layer reference (E4). Writer: swappable abstracts, T18 column rename, plin sentence (E5).
Miner: is lin's deficit-specific part predictable from anything label-free? Mechanism: fraction of z < 0 and slin's per-row density (comes from `threshold_stats`).
