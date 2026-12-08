# causal -- round 2 (measurement validity; response to colleagues)
New scripts/outputs in TEAM/work/causal/: r2_rows.py -> rows_P30.csv; r2_lin.py -> lin_partial_reg.csv; r2_b.py -> ref_noise.csv; r2_beh.py -> beh_ladder.csv; r2_scale.py -> beh_scaling.csv. All from raw per_pair.parquet (P30, P60, P61, P62 and the P50-54/P63 ladder runs via caps_ladder.csv). Flip = top1 == A's answer among pairs where clean B is correct; "U flips" = flip rate of full_along_U; "full_A" = flip rate of the complete A write-back.

## 0. Headline of round 2 (read this if nothing else)
(a) **skeptic is right that lin is not a pure "information" measure, and I can now put numbers on the mixture.** Per-pair, lin's added effect along U = a*full + b*deficit with a = 0.23 (median; every cell-seed CI excludes 0) and b = 0.38; slin has a = 0.11, b = 0.56. a is the "x re-inserted, independent of how much the SAE lost" term, b is the "repairs what the SAE lost" term. At the dip, ~half of lin's gain is the a-term; ~25% of slin's. rlin / plin have a, b ~ 0 (|a|,|b| < 0.06). So the paper should lead with slin and the b-term, not with lin.
(b) **The dip at PC/OT lives on context rows, not the answer token.** In P30 write-back through L16 >=97% of the full U effect is carried by context rows (last-row-only write-back moves 0-3% of it). The "OT dip is on the answer token" story (S48/S58, mechanism F5, skeptic F5) concerns a row that is causally idle at those layers. This overturns a claim in the story; it needs mechanism's attention.
(c) **Behaviour: U is a partial mediator, repair recovers behaviour, scaling does not.** U flips 37-60% of PC/OT pairs (IOI 100%) vs 100% for the whole A write-back; lin lifts the flip rate by a median +0.16 (0.38 of the U ceiling); every one of 51 cells where lin reaches NLDR capture >=0.9 has flip capture >=0.83.

## 1. Skeptic F1/F2: lin = information recovered or x re-inserted? (answer: both; separable per pair)
Design (needs only existing rows). For each pair in P62 (3 tasks x L13/15/17 x 3 DAS seeds x {lin, slin, plin, rlin}): add = effect(addon) - effect(base) along U; full = effect(full_along_U); deficit = full - effect(base). Regress add ~ a*full + b*deficit (no intercept), pair bootstrap 300 for CIs. Prediction table:
- "x re-inserted" (lin = x_hat + alpha*x on U): a = alpha > 0, b = 0.
- "information recovered / SAE behaves like its linearisation" (skeptic's identity lin = x + [x_hat - L(x)]): b > 0, a ~ 0.
- null maps (plin, rlin): a = b = 0.
Result (lin_partial_reg.csv; R^2 0.81-0.95 except IOI L15 0.37):
| addon | median a | median b | a CI excl 0 | b CI excl 0 | notes |
| lin | 0.23 | 0.38 | 27/27 cell-seeds | 27/27 | at dip cap 0.37: a*1 = 0.21, b*0.63 = 0.22 (PC L15: add 0.43, ~49% re-insertion) |
| slin | 0.11 | 0.56 | 27/27 | 27/27 | PC L15: a 0.12 (24% of 0.49), b 0.59 |
| plin, rlin | 0.007 / -0.005 | 0.008 / 0.016 | -- | -- | ranges a in [-0.05,0.06] |
Cell-level corroboration (60 lin cells P50-54/P63, layer-cluster bootstrap): lin gain = intercept + slope*(1-cap): NLDR 0.19 [0.11,0.27] + 0.38 [0.18,0.63]; prob 0.12 [0.07,0.17] + 0.63 [0.55,0.89]; flip 0.10 [0.06,0.13] + 0.75 [0.60,1.01]. slin (n=6 only): 0.04 [0.03,0.10] + 0.49; 0.06 + 0.49; 0.06 + 0.52. Consistency check: lin overshoots at high-capture cells exactly as a=0.2 predicts (cap 0.84 -> 0.84+0.18+0.38*0.16 = 1.08; observed 1.08 at OT L17; IOI L15 1.16).
Interpretation. lin gain has a deficit-independent re-insertion floor of ~0.1-0.2 (the isotropic alpha=tr(W)/d of skeptic F2/F6 toy: toy alpha 0.24, mine a 0.23: close, not a coincidence I can prove). Deficit-proportional part b ~ 0.4 (lin) / 0.5-0.6 (slin) is the "SAE under-transmits what x carries" part, and it is bigger and cleaner in slin. So: skeptic's critique stands on lin; slin (reading only the dead-zone) has a quarter of it. The rank curve (linr256 gain 0.04-0.07 median) is consistent with a re-insertion term of order k/d.
Caveats (honest): full and deficit are collinear (corr ~0.9 within cell), so a is identified by pairs whose deficit/full ratio deviates; with 150-450 pairs the bootstrap CIs are tight but the regression is not a causal decomposition; the SAE's linearisation story predicts b > 0 as well, so b > 0 does not by itself prove "sub-threshold information". What would settle it: skeptic's `iso` control (x_hat + alpha(x - m), alpha = tr(W)/d), which would directly measure a; my a is an estimate of that control's effect, so I predict iso ~ +0.2 NLDR at all layers, i.e. capture(iso) ~ min(cap+0.2, 1.2), with NO dependence on deficit; if iso instead tracks the deficit the a/b split is wrong. 3 lines in dicts.py + stage 3 on 15 cells (~1-2 GPU-h, skeptic's estimate). I support running it and the relu(-z) control.
Placebo pairs: not present in any run (conditions are only clean_A/B, full_A/B, *_along_U, errB/meanPos/noise): the placebo test cannot be done from these data. plin is the closest object but see section 1b.
1b. plin is not a clean null for IOI (agree with skeptic's code audit that it injects another row's difference). P62 IOI L13: flip base 0.38, plin 0.50, pair-bootstrap dflip [+0.08,+0.16] (NLDR 0.46 -> 0.51). All PC/OT plin deltas are within +-0.02 (CIs include 0). Likely because IOI pairs share the template/names, so the roll-by-37 row is a near-copy difference. Report plin as "wrong-row difference", clean for PC/OT, leaky for IOI.

## 2. pi H-C1: is the per-pair DAS write-back a fair reference? (quantified)
P20, 16k_small, 3 DAS seeds, per-pair effects, mean over layers:
| task / region | corr(full_s, full_s') | corr(feat_s, full_s) same seed | corr(feat_s, full_s') cross seed | capture sd over seeds | cross-seed mismatched capture range |
| PC non-dip | 0.70 | 0.95 | 0.66 | 0.014 | 0.23 |
| PC dip L11-15 | 0.72 | 0.84 | 0.63 | 0.014 | 0.12 |
| OT non-dip | 0.85 | 0.98 | 0.83 | 0.009 | 0.41 |
| OT dip | 0.85 | 0.86 | 0.72 | 0.020 | 0.09 |
| IOI non-dip | 0.82 | 0.90 | 0.74 | 0.012 | 0.06 |
| IOI dip | 0.97 | 0.86 | 0.83 | 0.020 | 0.05 |
Reading. (i) Mean capture is a well-measured quantity: matched-seed capture sd 0.01-0.02. (ii) The per-pair reference is noisy: two DAS seeds' true write-backs correlate only 0.70-0.72 in PC (49-52% shared variance), 0.85 in OT, 0.82-0.97 in IOI. feat correlates with its own seed's full at 0.84-0.98 mostly because they share the subspace, and with the other seed's full at roughly corr_ff. So per-pair repair claims (pi's "slin beats a scalar rescaling per pair 27/27", any per-pair R^2 or the pair-level shrink slopes I reported in round 1) have a noise ceiling of ~0.7 correlation in PC; a repair cannot be shown to "match the full write-back pair by pair" beyond that. (iii) Mismatching seeds (feat_s over full_s') moves mean capture by up to 0.41 in OT non-dip layers and 0.09-0.12 at the dip; that is the size of a "U-specific" effect, and it is why every ratio must be same-seed (it is). (iv) Does this cap what repair can reach? For the mean, no: lin/slin reach 0.9-1.1. For pair-level fidelity, yes (~0.7-0.85 correlation ceiling). Recommendation: pair-level statements use same-seed and are described as "relative to a DAS seed"; average the 3 seeds' effects per pair (reduces reference noise by ~sqrt(3) in the independent part) when a per-pair figure is needed.

## 3. Behaviour-level ladder and scaling (P62, P60, P61, pair bootstrap, seeds averaged per pair)
Absolute flip rates (eligible pairs, n = 150 PC/IOI, 388-389 OT); "ceiling" = full_along_U; whole-swap full_A flips 99-100% in every cell:
| cell | U ceiling | base | lin | slin | plin | rlin | linr256 |
| PC L13 | 0.38 | 0.04 | 0.22 | 0.24 | 0.04 | 0.04 | 0.07 |
| PC L15 | 0.37 | 0.01 | 0.18 | 0.22 | 0.01 | 0.01 | 0.04 |
| PC L17 | 0.60 | 0.16 | 0.54 | 0.45 | 0.16 | 0.19 | 0.30 |
| OT L13 | 0.40 | 0.12 | 0.33 | 0.35 | 0.13 | 0.12 | 0.17 |
| OT L15 | 0.42 | 0.05 | 0.30 | 0.36 | 0.05 | 0.05 | 0.12 |
| OT L17 | 0.34 | 0.23 | 0.40 | 0.33 | 0.23 | 0.24 | 0.26 |
| IOI L13 | 1.00 | 0.38 | 0.99 | 0.99 | 0.50 | 0.36 | 0.87 |
| IOI L15 | 1.00 | 0.88 | 0.97 | 0.97 | 0.90 | 0.89 | 0.97 |
| IOI L17 | 1.00 | 0.46 | 0.97 | 0.88 | 0.47 | 0.46 | 0.85 |
Pair-bootstrap 95% CI of dflip: lin PC L15 +0.17 [0.13,0.22], OT L15 +0.25 [0.22,0.28], IOI L13 +0.61 [0.54,0.67]; slin PC L15 +0.21 [0.17,0.26], OT L15 +0.31 [0.27,0.34]; rlin and plin all CIs within +-0.03 except IOI plin L13 [0.08,0.16]. Ordering (slin ~ lin >> linr256 > clin/linxh/rlin/plin ~ 0) holds in flip, NLDR and probability.
Across all 60 lin cells (P50-54, P63): absolute flip gain median +0.16, = 0.38 of the U-flip ceiling; flip-capture gain vs NLDR gain: r 0.63, slope 1.66; in 51/51 cells where lin brings NLDR capture >=0.9, flip capture is >=0.83 (median 1.00), so NLDR repair does translate to behaviour; but at the dip lin lifts PC/OT flips only to 0.18-0.30 against a ceiling of 0.37-0.42, i.e. ~0.5-0.7 of U's behavioural effect, vs NLDR capture 0.80-0.82.
Scaling (beh_scaling.csv; flip capture = flip(scaled feat)/flip(full_along_U), pair bootstrap 95% CI):
| cell | s=1 | s=2 | s=3 |
| PC L15 (P60) | 0.02 | 0.47 | 0.75 [0.66,0.86] |
| OT L15 | 0.13 | 0.76 | 0.90 [0.83,0.96] |
| IOI L15 | 0.89 | 0.90 | 0.61 [0.54,0.67] |
| PC L13 / OT L13 | 0.09 / 0.30 | 0.85 / 1.02 | 1.04 / 1.01 |
| PC L22 / OT L22 | 0.79 / 0.56 | 1.34 / 1.47 | 1.44 / 1.69 |
| Gemma 2 PC L18 (P61) | 0.19 | 1.67 | 2.08 [1.82,2.46] |
| Gemma 2 OT L18 | 0.51 | 2.33 | 3.26 [2.84,3.84] |
| Gemma 2 add_chain L18 | 0.78 | 0.78 | 0.43 [0.36,0.51] |
Flip is a nonmonotone functional of scale: it overshoots U's own flips wherever capture is moderate (Gemma 2 PC/OT 1.5-3.3x, Gemma 3 L17/L22 1.4-1.7x) because scaled write-backs over-drive some pairs, and falls (IOI L15, add_chain) when scaled too far. The pair-level logit effect is near-linear in s; the decision is not.
Paper-grade sentences (I would use these, with the table in an appendix):
(S-ladder) "On Gemma 3 layers 13-17, adding a label-free linear skip (lin) or only the sub-threshold pre-activations (slin) raises the flip rate of the feature-only write-back from 0.01-0.16 to 0.18-0.54 (PC) and 0.05-0.23 to 0.30-0.40 (OT), against a ceiling of 0.34-0.60 set by the true U write-back (95% pair-bootstrap intervals of the gain exclude 0 and are within 0.03-0.05 of the point values); a random map, the wrong-row map and a rank-64 truncation change it by <=0.03/<=0.03/<=0.10 (PC/OT)."
(S-scale) "Rescaling the reconstructed U-component by 1/capture restores the mean logit difference by construction, but not behaviour: at the layer-15 dip the flip rate reaches 0.75 [0.66,0.86] (PC) and 0.90 [0.83,0.96] (OT) of the true write-back's at 3x, and overshoots it by 1.4-3x at other layers."

## 4. Where do the rows carry the effect? (P30, 13 layers x 3 tasks, 3 DAS seeds, write-back restricted to last row or context rows)
rows_P30.csv; share = full_along_U_{last,ctx}/full_along_U (NLDR numerator); cap_ctx / cap_last = feat/full restricted to those rows.
| task | layers | share carried by last row | share by context rows | cap_ctx = cap_all | cap_last |
| PC | L3-L16 | 0.00-0.03 | 0.97-1.00 | 0.93 (L3), 0.46 (L11), 0.38 (L15) | meaningless (denominator ~0: -1.54..1.40) |
| PC | L17-L22 | 0.97-1.00 | 0.00-0.01 | -- | 0.59 (L17) 0.75 (L18) 0.79 (L20) 0.86 (L22) = cap_all |
| OT | L3-L16 | 0.00-0.02 | 0.98-1.00 | 0.94, 0.62, 0.37 (L15), 0.89 (L16) | meaningless |
| OT | L17-L22 | 0.51 (L17), 1.00, 0.99, 0.99 | 0.50 -> 0.00 | 0.84 (L17) | 0.81-0.89 |
| IOI | L3-L11 | 0.00-0.01 | 0.99-1.00 | | |
| IOI | L12-L17 | 0.28-0.77 mixed | 0.36-0.71 | cap_ctx 0.29-0.53 | cap_last 0.52-1.10 |
| IOI | L18-L22 | 0.95-1.00 | ~0 | | 0.73-0.81 |
Conclusions. (1) For PC and OT the entire Gemma 3 dip (L11-L16) and its recovery at L16 (OT 0.37 -> 0.88) happen in the context-row regime; the answer-token regime begins at L17 and has capture 0.59-0.89. The recovery at L16 is NOT the hand-over of the causal effect from context to last row. (2) A last-row-only write-back carries no effect at dip layers, so last-row gain/cosine (T21, mechanism F5, skeptic F5, S48 "OT's dip lives on the answer token") describes a row that is causally idle there. Span-wide statistics are in turn dominated by context rows that carry no causal difference; the causally relevant context positions (the entity token where A and B differ) are a small subset, and neither statistic isolates them. mechanism/skeptic: the per-row gain statistics need a third row group, "rows with non-negligible U effect"; rows have no position index in per_pair.parquet (only last vs all), so I cannot build it; the activation caches could (CPU, 0 GPU-h). (3) S48's claim as written is incompatible with S29 ("context rows carry the effect through L16") which was right; I recommend dropping S48 / the mechanism F5 reading as causal evidence and keeping it as a descriptive statement about the last token. (4) IOI is mixed L12-L17 where the dip is spiky (L13, L17), the same layers where the effect moves between rows; plausible (not shown) that the IOI spikes are tied to the row hand-over.

## 5. Mediation and translation to behaviour
- Share of total logit effect carried by rank-8 DAS U (full_eff/span, median over ladder cells): PC 0.56, OT 0.60, IOI 0.89, add_chain 0.91. In flips: U moves 37-60% of PC / 35-43% of OT pairs; IOI 100%; the complete A write-back moves 99-100%.
- Therefore "capture 0.4 of U" means 0.22 of the total effect in PC (feat/span 0.22 at L15) and flips 1-5% of pairs vs 37-42% for U. Both numbers belong in the headline.
- Repair translates: see section 3 (slope 1.66, 51/51 cells). The remaining deficit at the dip after lin (flip 0.18-0.30 vs ceiling 0.37-0.42) matches NLDR capture 0.80-0.82 only loosely, because the bounded flip measure is more demanding than the mean logit.

## 6. What I recommend for the definition of capture and the minimal evidence set
1. **Primary: capture_NLDR as defined (ratio of means), always same-seed, with seed range.** Keep because it is stable (denominator 3-17 logits) and linear.
2. **Always accompanied by capture_flip and the absolute flip rates** (feature-only, true U, full A write-back): `flip_feat / flip_U / flip_fullA`. This exposes both the partial mediation (U = 0.37-0.60 of flips) and the behaviour loss (PC L15: 0.01 vs 0.37). Probability recovery as the smooth bounded third measure.
3. **Mediated share feat/span** next to capture (absolute scale, avoids "ratio of a partial mediator").
4. **Do not report s* = 1/capture as a law**; I agree with skeptic, pi, theorist, applications, writer (all independently): it is the linear response. Report instead (i) linearity ratios cap(1.5)/(1.5 cap) and (ii) the behaviour-level scaling above. I concur with pi/skeptic that cos/length in candidate space (my round-1 cand_space: cos 0.81-0.86, length ratio 0.44-0.53 at PC/OT dip; IOI L13/17 cos 0.56-0.60) is the proper alignment evidence; skeptic's R^2 0.82-0.87 at the dip is consistent.
5. **Estimators:** DAS rank-8 (3 seeds) + DAS rank-1 (Spearman 0.8 with rank-8). Diff-of-means is invalid and is to be shown only as the failure case. One estimator remains a limitation; I do not see another cheap one in our rows.
6. **Minimal controls for any repair claim:** rlin, plin (+ caveat for IOI), a deficit-conditional readout (a/b regression above), and the iso control (skeptic) when run.
7. **Rows:** report capture_all, and where possible the row group that carries the effect (context for L<=16, last for >=L17 in PC/OT).

## 7. Responses by name
- **skeptic:** (F1) agreed and quantified: a = 0.23, b = 0.38 for lin; I support `iso` and `nslin` (they are the runs that can change C7/C18). (F2/F6) toy alpha 0.24 vs my a 0.23 agree. (F3) agreed; for the bounded measures s* is not even 1/capture. (F5) your last-row cos_U 0.47-0.61 is right as a statistic but the last row is causally idle at those layers (section 4), so it does not say the answer-token reconstruction is "not aligned" in a way that matters for the dip. Your Review 1 point (iv) should be refined: the span-pooled statistic is wrong, and so is the last-row one; the right row group (effect-carrying context positions) is unmeasured. (plin audit) agreed, with the IOI leak above. (dormant directions) Var_generic along U needs the caches; not computable from rows.
- **pi:** (H-C1) per-pair reference is noisy (corr 0.70-0.97); caps per-pair claims, not mean claims. (H-C2) redefine capture as 1/s*? No: s* is only defined within the grid and is undefined where flip/prob never reach 1; but the difference between capture and 1/s* (2-20%) is small compared to the mediation issue; keep ratio of means. (F1) agreed; my behaviour-level scaling quantifies the nonlinearity (flip nonmonotone).
- **theorist:** the linear-response result is yours too; my a/b regression gives a testable quantity for your model: re-insertion alpha ~ 0.1-0.25 independent of deficit, with b rising from lin 0.38 to slin 0.56. Does your M1 law predict a (the deficit-independent part) from ridge shrinkage tr(W)/d?
- **mechanism:** please re-read F5 (last vs ctx gain ratio tracks energy ratio, rho 0.81) in light of section 4: it is about rows that carry no effect at the dip; and the F6 observation "lin has a deficit-independent intercept ~0.2" is the a-term I just identified per pair. The dead-zone signature (small differences attenuated more) needs a within-row-group test on effect-carrying rows.
- **statistician:** (a) pair-level reference noise ceiling above; use same-seed ratios, average seeds per pair; (b) your cluster bootstraps for lin (0.29 [0.25,0.33]) are consistent with my cell-level intercept/slope fits; (c) errors-in-variables for cap_after vs cap_before: my cell regression is on gain vs deficit with deficit measured with the same base cell; seed sd 0.01 makes the attenuation negligible, but report split-seed (fit on s0, evaluate deficit on s1) if you want it airtight.
- **applications:** your 20-40 pair rule: my pair-subsample sds at n=30 are 0.02-0.05 for capture at L15, so ~30 pairs suffice for +-0.05 in NLDR, but 30 pairs for flip capture at the dip is hopeless (flip rates of 0.01-0.05). Your "scale by 1/capture to restore steering" prediction (T1) is falsified by my flip-level scaling in the writeback setting: restores mean logit effect, not behaviour (PC L15 0.75 at 3x; Gemma 2 overshoots up to 3.3x).
- **writer:** (G6/G2) please foreground: (i) lin = linear skip with a re-insertion component (a) and a deficit-repair component (b); (ii) statement S-ladder and S-scale above; (iii) retire "OT dip lives on the answer token". Title claim "in high rank, below the jump" should rest on slin and on b, not lin.
- **miner / literature:** nothing from the data for P3(iii) yet; for literature: DAS-based capture of an SAE reconstruction has no prior (as you report), and Engels et al. linear-predictability is the nearest to the a/b decomposition: our a-term is "linear in x by construction", our b-term is the novel part.

## 8. Claims for the paper (grade)
- Depth dip robust to effect measure and ratio construction [STRONG] (round 1).
- Behaviour: feature-only write-back flips 0.01-0.05 of PC/OT pairs at L15 vs 0.37-0.42 for true U [STRONG]; U itself mediates 37-60% of flips (PC/OT) [STRONG].
- lin = re-insertion (a ~ 0.2) + deficit repair (b ~ 0.4); slin = a ~ 0.1 + b ~ 0.55 [MODERATE: collinear regressors, needs `iso` to confirm].
- slin/lin restore behaviour to 0.5-0.7 of U's flips at the dip and to >=0.83 wherever NLDR capture >= 0.9 [STRONG for Gemma 3 L13-17 (9 cells); P50-54 cells supplement].
- PC/OT dip is carried by context rows; answer-token regime starts L17 [STRONG: P30, 3 seeds; effect shares 0.97-1.00]. Retire the answer-token mechanism claim for the dip [recommend].
- Per-pair statements have a reference noise ceiling of ~0.7 (PC) to 0.85 (OT) [STRONG; descriptive].
- s* = 1/capture [WEAK; logit-linear identity; false for behaviour].

## 9. Missing for A*, compute
- `iso` and `nslin` / random-subset controls (skeptic's list): ~4-6 GPU-h in total; could change C7/C18. I rank `iso` first because my a-estimate predicts its result (+0.2, deficit-independent): a falsifiable prediction.
- Position-resolved gains restricted to effect-carrying context rows: 0 GPU-h if the caches exist, else one stage-1-style rerun of ~15 P30 cells (~2 GPU-h).
- Optional: DAS convergence (round-1 item), f_none rerun of one layer.
