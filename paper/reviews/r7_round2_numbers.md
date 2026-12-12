# R7 round-2 numbers and claim-consistency audit

Read-only audit of paper/main.tex and paper/appendix.tex (plus generated paper/tables/*.tex). Recomputed from analysis/batch7/{arms_cells,arms_flips,titration_le2_cells}.csv, contrasts.json, verdicts.txt, ts_log.txt, scripts/analyze_batch7.py, and paper_artifacts/tables/T01,T03,T03b,T06,T08b,T08c,T10,T16,T18. g3 = Gemma 3 1B, g2 = Gemma 2 2B.

## 1. Round-1 fix list: application status

| R2 fix | Status | Note |
|---|---|---|
| 1 doubling sentence, layer means, Fig 2 caption | APPLIED, correct | per-layer cap(2) .73-.995 and flip(2) .87-1.13 verified |
| 2 L15 range 0.37-0.39 (abstract, Fig 1, Sec 3), ">=0.9 at layers 0-3" | APPLIED, correct | small-L0 L15: OT .370, PC .385; dense .487/.607; L0-3 both >= .93 |
| 3 flip 2% / 29% | APPLIED, correct | see 2a |
| 4 "recover most of it" -> 72-80% / 35-52% | APPLIED, consistent with table | see 2b and problems P2, P8 |
| 5 Spearman labels | APPLIED numerically (0.92 over 24, 0.97 over 12) | but the neighbouring gamma_U definition is wrong, P3 |
| 6 alpha scope, C1 5 cells | APPLIED, correct | iso .188/.211, isot .413/.341, 6-cell lin-iso +0.083 |
| 7 rank law k=64, H10 | APPLIED, correct | P62 recompute: median .104, max .307 |
| 8 36-65x | APPLIED, correct | 65.27 / 54.77 / 36.00; 10.32 / 6.60 |
| 9 appendix atlas wording | APPLIED, correct | |
| 10 regression sentence (58 cells) | APPLIED, correct | |
| 11 gamma ratio "0.45-0.57 over layers 0-10", capture 1.0 -> 0.57 | APPLIED, correct | ratio .453-.571 at L0-10 (T06); PC small-L0 L10 .574 |
| 12 380 add-on fits / 438 rows | APPLIED, correct | 384 add-on rows + 54 baselines = 438 |
| 13 "about 60%" | APPLIED, correct | |
| 14 verdict C2b contrasts, P62/63 slin, Gemma Scope / Scope 2, "8 of 13 Gemma 3" | APPLIED, correct | |
| 15 housekeeping | PARTLY | KL "(Gemma 2)" present in main Sec 7 but not in appendix Sec "Repairs that did not work"; "300 train / 150 test" still unfixed (OT = 450); T10 column resolved: "0.16-1.03x" is `ce_over_noise` = `splice_over_perturb`, perturb = x + equal-norm isotropic eta, so correct as labelled; "no rise beyond +0.05" applied (L22 .047, L24 .015) |

## 2. New numbers re-checked

| Claim | Status | Data |
|---|---|---|
| 2a flip capture 2% (PC) / 29% (OT) at g3 L15 | OK | arms_flips.csv base .0174 / .2933 |
| true flip rates 38% / 42% | OK | true_flip .382 / .419 (IOI .998) |
| Shares table, g3: slin .92, mirror .80, far .78, rand .72-.74, near .47 | OK | ratio of mean gains .916/.800/.778/.722,.740/.473 |
| Shares table, g2: isot 1.16, slin .54, mirror .52, far .39, rand .35-.36, near .31 | OK | 1.157/.536/.521/.387/.356,.351/.308 |
| Shares table, **g3 isot 1.08** | **WRONG** | ratio of means 1.071 (=.413/.385); mean of per-cell ratios 1.086. Neither gives 1.08 with the other columns' method. Use 1.07 (see P1) |
| "every band except near recovers 72-92% of lin's gain" (g3) | OK | .72-.92 |
| Abstract "72-80% (35-52% on Gemma 2)" for mirror, far, random half | OK, consistent | g3 .72-.80, g2 .35-.52 (mirror .52, far .39, rand .35/.36); the body table also lists slin (.92/.54) and near, which the abstract does not name; the abstract's "Gemma 3 bands recover .72-.92, Gemma 2 .31-.54" is the superset and is consistent |
| flips layer means 0.87-1.13 | OK (union) | g3 .870-1.131, g2 .929-1.094 |
| capture "per layer 0.73-1.0" | OK (union) | g3 .786-.935, g2 .730-.995 |
| "late layers no rise beyond +0.05" | OK | g3 L22 +.047 (OT cell rise -0.06), g2 L24 +.015 |
| 252 atlas cells | OK | 156 g3 + 96 g2 |
| 54 lin cells, 58 with refusal | OK | T03 58 rows (4 refusal); T03b lin 54 |
| ~380 add-on fits, 438 rows | OK | 384 + 54 |
| Spearman 0.92 (24 cells) / 0.97 (12) | OK numerically | gamma_U vs capture: .920 (P42), .965 (P51) |
| gamma ratio 0.45-0.57 over layers 0-10 | OK | .453-.571 |
| capture 1.0 -> 0.57 (PC small L0, L0-L10) | OK | .991 -> .574 |
| Verdict table: C1 +.198 [.140,.273]; +.094 [.001,.170]; C2a -.264 / -.148; C2b -.268 [-.407,-.151] / -.078 [-.107,-.040]; ratios .61 / .80; C3 -.023 [-.073,.038] / +.003 [-.030,.032]; rule 4 9/9 mean .54, L22 .44-1.05 | OK numerically | contrasts.json, verdicts.txt, TITRATION.md |
| Sec 5 arm means (g3 9 cells, g2 6 cells), flips .39/.87/.93 | OK | exact |
| Step table, rises, 51-65% flips | OK | |
| thrstats: 1411/1233/842, 875/497, 7-10x, 36-65x | OK | |

## 3. Problems found (with exact replacement text)

| # | Severity | Where | Problem |
|---|---|---|---|
| P1 | low (number) | main.tex Table `tab:shares`, g3 isot | 1.08 should be 1.07 |
| P2 | medium | main.tex Sec 3 "Where the loss sits" | gamma_U is defined as a ratio of lengths, but the quoted range 0.46-0.86 is `length_U`; the Spearman and last-row values (.31, .84) are for `gamma_U`, the regression gain (P42 gamma_U range .65-.92; length_U .46-.86; Spearman with length_U .94/.97) |
| P3 | medium | appendix.tex Table `tab:verdicts` caption | caption says "95% intervals"; C1, C2b, C3 intervals are Bonferroni 98.75% layer-cluster intervals (ALPHA = 0.05/4 in analyze_batch7.py) |
| P4 | medium | appendix.tex `tab:hyp` H23 | "supported for p<=2 at all tested layers" contradicts main Sec 4 ("no rise" at Gemma 3 L22, Gemma 2 L24) |
| P5 | medium | main.tex Limitations (iv) | "pre-registered controls passed two of four rules" is not supported by the verdict table: C1 passes on Gemma 3 only, C2a and C2b fail, rule 4 half-passes |
| P6 | low-medium | main.tex Sec 5 No-band-specificity bullet and appendix Caveats (iii) | "far holds ~7x more entries" is Gemma 3 only (far/near entry ratio = (1-near_frac)/near_frac: g3 7.3/8.1/7.3; g2 4.6/4.0) |
| P7 | low-medium | main.tex Fig 3 caption | "bands ... other than the dead zone" contradicts the abstract/bullets, where the far half (inside the dead zone) is one of the recovering bands |
| P8 | low-medium | main.tex Isotropy bullet last sentence vs rank-law bullet | "Along the task subspace lin acts like a typical direction" is exactly isotropy (beta = 1), but Gemma 3 beta = 0.73 [0.62, 0.90] excludes 1 (the R2 fix list asked for this change; not applied) |
| P9 | low | appendix.tex `tab:verdicts` rule-4 rows and rule text | rule 4 uses cap(4) - cap(1/4) (off-distribution, per main Caveats) and was pre-registered for ">=5/6 dip cells" while 9 cells are reported; rows do not say p=4; main text says p<=2 is the post hoc analysis |
| P10 | low | appendix.tex `tab:verdicts` C1 g2 | +0.094 is over 5 cells (main says so) but the table is silent |
| P11 | low | appendix.tex Sec "Repairs that did not work" | KL+MSE fine-tune numbers lack "(Gemma 2)" |
| P12 | low | appendix.tex Protocol, main Sec 2 | "300 train / 150 test pairs per cell" vs OT n = 450 (tab_atlas_n, arms_cells); Sec 2 "more for OT in some runs" is in fact all OT atlas cells |
| P13 | low | appendix.tex `tab:hyp` H11 | "mirror, far and random halves recover as much" is ambiguous and over-reads: 72-80% of lin's gain on g3, 35-52% on g2 |
| P14 | cosmetic | appendix.tex Prop 3 `(k/d)^p` vs main `beta` | p is also the step size; use beta |

Exact replacements:

P1. Table `tab:shares`, Gemma 3 row: `Gemma 3 & 1.08 & .92 & ...` -> `Gemma 3 & 1.07 & .92 & .80 & .78 & .72--.74 & .47\\`.

P2. Replace "Write $\gamma_U$ for the ratio of the lengths of the reconstructed and the true difference along $U$ and $\cos_U$ for their cosine. On Gemma~2, $\cos_U=0.95$--$0.99$ and $\gamma_U$ ranges $0.46$--$0.86$; capture tracks $\gamma_U$" with "Write $\gamma_U$ for the regression gain of the reconstructed on the true difference along $U$, $\cos_U$ for their cosine and $\ell_U$ for the ratio of their lengths. On Gemma~2, $\cos_U=0.95$--$0.99$, $\ell_U=0.46$--$0.86$ and $\gamma_U=0.65$--$0.92$; capture tracks $\gamma_U$". Also change the later "scaling it by ... aligned, shortened copy" sentence only if you want to cite $\ell_U$; it is fine as is.

P3. Caption: "Pre-registered verdicts (layer-cluster 95\% intervals)." -> "Pre-registered verdicts (layer-cluster bootstrap, Bonferroni-adjusted 98.75\% intervals)." Also in main Sec 5 "Contrasts (change in capture, 54 cells; layer-cluster intervals)" add nothing (95% there is from the team statistician; fine), but in the Isotropy bullet after "C1: $+0.198$ [0.140, 0.273]" no change needed once the appendix states the level.

P4. H23 verdict: "supported for $p\le2$ at all tested layers (post hoc)" -> "supported for $p\le2$ at all tested layers except the last (Gemma 3 L22, Gemma 2 L24), where the true response saturates (post hoc)".

P5. Limitations (iv): "and the pre-registered controls passed two of four rules" -> "and of the pre-registered rules only C1 (Gemma 3 only) and the dip half of rule 4 passed, while C2a, C2b and the clean-layer half of rule 4 failed".

P6. Bullet: "(far holds $\sim7\times$ more entries; near is $\sim5\times$ more effective per entry)" -> "(far holds $\sim7\times$ more entries on Gemma~3 and $\sim4$--$5\times$ on Gemma~2; near is correspondingly more effective per entry)". Appendix Caveats (iii): same edit. (The "$\sim5\times$ more effective per entry" figure comes from a team note, not recomputed here; if kept, flag it as g3.)

P7. Fig 3 caption: "bands of the encoder pre-activations other than the dead zone also recover much of the loss (Gemma~3), less on Gemma~2." -> "bands of the encoder pre-activations (mirror, far half, random half) also recover 72--80\% of \lin's gain on Gemma~3 and 35--52\% on Gemma~2."

P8. Isotropy bullet: "Along the task subspace \lin\ acts like a typical direction." -> "Along the task subspace the repair is exactly isotropic on Gemma~2 ($\beta=1.00$) and mildly steeper than isotropic on Gemma~3 ($\beta=0.73$, \cref{} below)." (Replace the cross-reference with plain "see the rank-law bullet" if no label exists.)

P9. Verdict table rows: "Rule 4: dip rise $\ge0.2$" -> "Rule 4: rise cap(4)$-$cap($\tfrac14$) $\ge0.2$ at dip layers" and "Rule 4: clean layers flat" -> "Rule 4: rise at clean layers small". In the rules paragraph change "titration rise $\ge0.2$ in $\ge5$/6 dip cells" to "titration rise cap(4)$-$cap($\tfrac14$) $\ge0.2$ in $\ge5$/6 pre-registered dip cells (9 cells reported)".

P10. C1 Gemma 2 cell: "$+0.094$ [0.001, 0.170]" -> "$+0.094$ [0.001, 0.170] (5 cells; $+0.083$ over 6)".

P11. "KL+MSE fine-tuning cuts held-out CE" -> "On Gemma~2, KL+MSE fine-tuning cuts held-out CE".

P12. Protocol: "300 train / 150 test pairs per cell" -> "300 train / 150 test pairs per cell (450 test pairs for object tracking)". Sec 2: "150 test pairs per cell (more for OT in some runs)" -> "150 test pairs per cell (450 for object tracking)".

P13. H11 verdict: "\textbf{not specific}: mirror, far and random halves recover as much (batch 7)" -> "\textbf{not specific}: mirror, far and random halves recover 72--80\% of lin's gain on Gemma 3 (35--52\% on Gemma 2), comparable to slin (batch 7)".

P14. Prop 3: "$(k/d)^p$" -> "$(k/d)^\beta$".

## 4. Cross-document consistency (abstract / intro / body / captions / appendix / ledger)

- Abstract, intro bullet 1, Sec 3 "Behaviour": 2%/29% and 38%/42% all agree. Abstract "0.37-0.39 at layer 15" agrees with Fig 1 caption and Sec 3. OK.
- Abstract and Sec 4 and intro bullet 2: 86-90% / 53-63% / per layer 0.73-1.0 agree.
- Abstract "72-80% (35-52% Gemma 2)" agrees with `tab:shares` for mirror, far, random half; the Sec 5 bullet's "72-92%" adds slin; no contradiction, but state in the abstract that near is the exception if space permits: add "(near half: 47\%)" after "Gemma 3".
- Appendix `tab:hyp` H22 "isot >= lin" agrees with shares (1.07 / 1.16).
- Appendix `tab:hyp` H23 contradicts Sec 4 late layers (P4).
- Limitations (iv) contradicts verdict table in spirit (P5).
- Hypothesis ledger H10 (31% / 14% medians) agrees with Sec 5 rank law and T18.
- Generated appendix tables vs main text: `tab_arms` reproduces all fifteen cell values (means .550/.935/.963/.737/.903/.858/.732/.850/.828/.835 and the g2 set verified from arms_cells.csv); `tab_armflips` matches arms_flips.csv (L15 PC .02, OT .29; true_flip .38/.42); `tab_titration_le2` matches titration_le2_cells.csv; `tab_thrstats` matches ts_log; `tab_ladder_agg` lin mean .285 over 58 cells matches "+0.29"; `tab_p62` k=64 matches the 10%/31% claim. No discrepancies.
- Appendix index says P68/P69 "not yet run (planned)" while main Sec 6 reports five-dictionary threshold statistics (these come from the box, not P68/P69) and Limitations (v) says alpha_isot prediction is not established: consistent.
