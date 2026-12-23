# ACL 2027 (via ARR): plan to submission (rewritten 2026-12-23)

## Facts
- ARR deadline **Mon 4 Jan 2027, 23:59 UTC-12**; conference Kyoto, 17-22 Aug 2027. Long paper: 8 pages of content + mandatory Limitations (not counted) + references and appendix; two-way anonymous; no concurrent submission (so not ICML 2027 too). First call: https://www.aclweb.org/portal/content/acl-2027-first-call-papers ; re-read https://aclrollingreview.org/cfp and https://2027.aclweb.org/calls/main/ before submitting (author / reviewer registration duties not confirmed).
- Paper folder: `paper/` (acl.tex, abstract.tex, appendix.tex, figs_src/, scripts/, Makefile). Numbers: `results_all/`; check with `python analysis/meta/paper_check.py`.

## Data: frozen
All pre-set readings of batches 1-11 are in (Gemma 3 4B mostly out of memory: preliminary only). **No new experiments** unless the cold read finds a blocking hole.

## The story, one line per section
1. Intro: a patch routed through an SAE reconstruction arrives attenuated, and fidelity numbers do not tell you by how much.
2. Setup: capture = routed effect / direct effect on a rank-8 causal subspace, at several step sizes.
3. Mid-depth: capture drops where FVU looks ordinary.
4. Step size: on templated tasks smaller steps lose more; on natural tasks the natural-step loss persists, the slope does not generalise.
5. What sets it: L0 more than architecture; training setup too; a trained skip raises it while FVU gets worse.
6. Mechanism: dilution and thresholding (heuristic).
7. Turning it up: label-free readouts restore the mean, not every setting; steering; what failed.
8. Conclusion: report at least two step sizes; do not read capture off a fidelity number across layers or training setups.

## Claims (abstract and intro must say no more than this)
| claim | evidence | scope | where |
|---|---|---|---|
| Reconstructions attenuate causal steps | 241 of 242 titrated settings below 1 | post hoc pooling; mostly Gemma 2 layer 12 | 1, app:more |
| Loss grows for smaller steps | 0.53/0.63/0.86, 0.63/0.80/0.90 | templated tasks, p<=2 (post hoc); fails on agreement; flat at deepest layers | 4 |
| Fidelity misses the mid-depth drop | layer sweep | 6-13 effective layers, underpowered | 3 |
| Sparsity more than architecture | 7 architectures, 3 widths, 4 depths; seeds | one suite; seed noise ~ architecture spread | 5 |
| Training setup matters; FVU does not transfer | from-scratch TopK 0.14-0.19 below the suite line; skip +0.13..+0.19 with worse FVU | Gemma 2; post hoc for the cross-setup part; CE and generic gain still rank well | 5, app:more |
| Label-free readouts restore mean capture | 0.94-1.03 over steps | templated tasks; 20% of settings in band; overshoot on natural tasks | 7 |
| Steering | same attenuation on 4 tasks | only IOI flips answers | 7 |

## Work, in order
| by | what | who |
|---|---|---|
| Dec 23 | decide: keep the reorganised paper text; commit it | user |
| Dec 24-26 | rewrite the abstract from the claim table (it has grown clause by clause; 235 words, aim <=200) and check the intro bullets against it | Claude, user approves |
| Dec 24-26 | main-text space: give the skip result and the agreement failure a sentence each in section 5/4; move steering detail (per-layer flips) to the appendix; consider a small fig_recipes panel next to fig_recipe_gap | Claude |
| Dec 26-28 | appendix pass (48 pages): order, duplicates, every section cited from the main text, ledger rows 36-39, "Three of the four failed" count | Claude |
| Dec 28 | **content freeze** | |
| Dec 29-30 | cold read of the PDF as a reviewer; fix only | user + Claude |
| Dec 30-31 | bib TODOs (bussmann2025matryoshka venue; mcdougall2025gemmascope2 author order), ARR Responsible NLP checklist answers, PDF metadata (Title/Author currently empty) and anonymity | Claude drafts, user fills the form |
| Dec 31-Jan 1 | anonymous release archive incl. results_all (strip branch names, server paths, hostnames, run manifests with user paths) | Claude builds, user uploads to the anonymising mirror |
| Jan 2-3 | final build (`make pdf`), paper_check, upload to OpenReview | user |

## Known risks a reviewer will raise
Rank-8 DAS subspace only (U carries 0.1-0.25 of country-capital); two small models; step-size range restricted post hoc; one training seed for the skip; steering flips on one task; many exploratory analyses (stated in Limitations).
