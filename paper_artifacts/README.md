# Paper artifacts (analysis, findings, figures, audit)

Everything needed to write the paper from the evidence we have, in one place. Regenerate with:
```bash
python scripts/export_paper_tables.py --res <extracted result branches> --out paper_artifacts/tables     # needs the raw run extracts (dev machine)
PYTHONPATH=scripts python scripts/make_figures.py                                                          # tables -> figures (png + pdf + CAPTIONS.md); tables only
```
| path | content |
|---|---|
| `findings/THE_STORY.md` | **start here**: the whole project as one readable story (question, method, seven chapters, hypothesis ledger, experiment index, final claims) |
| `findings/CONSOLIDATED_FINDINGS.md` | the 2026-12-09 audit view: what the paper can claim, what was corrected, what eight audit angles added, the final experiment box |
| `findings/CLAIMS_LEDGER.md` | every claim, grade, strongest objection, settling experiment |
| `findings/FINDINGS_CATALOGUE.md` | row-level record of all findings (S / R / O ids; sections A .. A7) |
| `findings/PAPER_PLAN.md`, `WRAPUP_PLAN.md`, `RESEARCH_STATE.md`, `NEXT_BATCH6_PLAN.md` | thesis, figures, timeline, decision rules, the last box |
| `figures/` | 22 figures (png, pdf) and `CAPTIONS.md` with a caption for each |
| `tables/` | curated CSVs behind the figures (T01 ... T17) |
| `audit/` | the eight independent audit reports + the briefing they were given |
| `docs/` | earlier plans and runbooks (batches 2-5), next steps |
| `PROVENANCE.md` | which experiment came from which results branch / analysis directory |
| `../analysis/` | per-batch analysis outputs (REPAIR.md, ATLAS.md, MECHANISM.md, TRAIN.md and CSVs) |

## The story in six lines
1. Capture of a causal subspace by the dictionary's features falls with depth (Gemma 3: a mid-depth dip; Gemma 2: a late decline) and standard fidelity metrics do not track it (Figs 1-3, 15).
2. The loss is diffuse across pairs (Fig 4); the reconstructed difference has the right length but loses direction (Fig 5), and along the task subspace it is aligned but attenuated (Figs 6-7, object tracking on the answer token).
3. It is carried by latents that switch on / off (Fig 12), and is not specific to answer-relevant differences (Fig 16).
4. A ridge of the error on x (generic text, no labels) restores capture on both models and several dictionary types; a random map, a map of the reconstruction, and a map of the active codes do not (Figs 8-10): the information is in x, not in the codes.
5. The causal error is high-rank (Fig 11); label-free low-rank repairs, scalar gains, KL fine-tuning (small) and our difference loss do not fix it (Fig 13).
6. The final box closed the loop: the recoverable information is the sub-threshold part of the encoder's pre-activations (slin), the repair is high-rank, it is about this token's x (plin ~ 0), and along the causal subspace the reconstruction is an aligned copy shrunk by exactly 1/capture (Figs 17-22).
