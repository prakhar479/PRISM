# Reviewer report: skeptical ICML review of the batch-5 paper, and the last experiment box

Scope: docs/PAPER_PLAN.md, docs/CLAIMS_LEDGER.md, docs/FINDINGS_CATALOGUE.md (A to D), docs/NEXT_BATCH6_PLAN.md. I read the docs only and did not re-run analyses. Where a doc number is internally inconsistent I say so. Effort estimates in GPU-hours are my scaling from the batch sizes in the docs (batch 5: two boxes of ~16 h; batch 6: one job of 10-14 h), so treat them as +-50 %.

## 1. Three damaging reviews

### Review 1 (soundness, the headline claim C7 / S31 / S40)
Main point: "The 'information' rung is not a control for information. `lin` is a full-rank linear skip fitted to predict the error from x. It improves the dictionary as a dictionary: CE 0.22 -> 0.13 and FVU 0.16 -> 0.10 at Gemma 3 L13 (S41). Any repair that lowers CE and FVU may lift capture. The 'null' that the paper relies on, `rlin`, is not matched: it is a random map of the same norm that raises CE by +1.4 nats (S40), so its closure of ~0 is a floor effect and says nothing about whether a matched-quality non-information repair would help."
- Data that would answer it: (a) a CE/FVU-matched control (a repair that buys the same CE drop without reading x, or lin's CE drop realised by a shrunk / rescaled dictionary); (b) the existing KL-fine-tune result is a partial natural control: CE -27 % yields capture +0.02-0.05 (S33, S46), while lin's CE -40 % yields +0.35. That contrast favours the paper, but it is two tasks and is not formalised; (c) lin on shuffled-token x (same regressor distribution, wrong token), which tests token specificity.
- The linxh / clin nulls are also weaker than they look: xh and active codes are nonlinear functions of x that have already lost the information, so "codes do not help" is partly "the encoder and decoder are lossy", a statement about the SAE, not about the codes as a representation.

### Review 2 (novelty and framing, C7, C8, C3, Engels et al.)
Main point: "Engels et al. showed the SAE error is linearly predictable from x. Gurnee showed error splicing is pathological. Gao et al. showed CE does not track NMSE across layers. This paper adds one causal angle (DAS capture) and a linear skip. The mechanistic story ('information thresholded away, switch-dominated, high-rank') is not tested: slin is not run (S42, zlin void), the thresholds rung is broken (thr<p> adds hundreds of latents at L13), and the mid-depth dip is Gemma 3-only (S45). What is left is a negative result about SAEs plus a recommendation to add a skip connection, which is a known move."
- Data that would answer it: slin / clin on the sub-threshold part (batch 6), the rank curve of lin (k = 8 ... full) to show whether the information is high-rank or whether a dense ridge simply has more parameters, and a literature check for 2025-26 causal-faithfulness work (C3 and the S22 threat list both ask for it).

### Review 3 (significance and soundness of the depth claims, C2, C3, C17, S43)
Main point: "The depth story rests on one dictionary family per model, 3 tasks with one shared dictionary per layer (S16' in the A2 table says the tasks share one dictionary per layer, so their agreement is not replication), and 150 pairs. The negative 'no fidelity metric predicts depth' is C3 'SUPPORTED', but the effective n is 6-7 with CIs spanning 0 (S18', S27, S37). Absence of significance is being written as a finding. C17 says gamma_U tracks capture (rho 0.9-0.97), but gamma_U is nearly the linear part of capture (the ledger admits this), and object tracking, the one task where it matters, breaks the pattern (gamma_U 0.98-1.00 while capture is 0.39, S43). A reviewer will say the 'attenuation' story is contradicted by the one task that was tested."
- Data that would answer it: the batch-6 oracle scaling on P60/P61 with the pre-set rule (already planned), n_test 450 on the dip cells, and an independent second dictionary family on Gemma 3 at the dip layers.

## 2. Claims-evidence matrix

Strength reflects the docs as written, after my own check of the evidence chain. "Biggest hole" is the single issue I would fix first.

| claim | evidence ids | strength | biggest hole |
|---|---|---|---|
| C1 SAE features carry most, not all, of a DAS subspace's effect | S1, S2, S10, S12, S35 | strong (within this protocol) | Only DAS is used as the causal estimator; the "disjointness asserted in code" is not a verification (open item in the A2 review table) |
| C2 Mid-depth dip on Gemma 3 only; Gemma 2 has late, task-dependent decline | S16', S45, S38 | moderate | Two models, one dictionary family each, 3 tasks sharing one dictionary per layer; the dip's sharpness is task-dependent (IOI double dip) |
| C3 No fidelity metric predicts where depth hurts (negative) | S18', S27, S37 | weak (listed as SUPPORTED in the ledger; it should not be) | Effective n ~6-13, CIs span 0 for most metrics; absence of a significant correlation is not a finding |
| C4 Deficit is generic (placebo, random subspaces) | S24 | weak to moderate | Holds for PC and IOI, fails for OT (rho -0.62); the whole-difference gamma hides the subspace |
| C5 Direction, not length, is the deficit | S21 (corrected in A5), S43 | moderate (whole diff) / pending (along U) | Length ratio is near 1 only because energy lies outside U; along U the length is attenuated (length_U 0.27-0.86), which contradicts "length is fine" |
| C6 No post-hoc gain restores capture | S25, R10 | strong (negative), narrow | Gains were fitted on different-document differences (gamma ~1), not on local differences; the length argument carries the rest |
| C7 Causal dark matter is information in x: lin repairs, rlin / linxh / clin do not | S31, S40, S41 (58-cell count is in S40, not S31) | moderate; the ledger's "SUPPORTED" overstates it | rlin is not matched on CE (CE +1.4): floor effect. lin improves CE and FVU, so it may be a general fidelity gain. No CE/FVU-matched non-x control |
| C8 Missing information is high-rank (no label-free k<=32 repair) | S32, R9 | moderate | The oracle is variance-ranked, not task-ranked; lin itself is full-rank, so the rank claim and the lin claim are not tested against each other. A low-rank lin curve would test it directly |
| C9 KL+MSE fine-tune repairs a little | S33, S46 | moderate (small) | "SUPPORTED" for +0.02-0.05 is generous; gap closure on 2 tasks; a single seed pair |
| C10 Difference-aware loss is negative | S34, R11 | moderate (one loss design) | Only one loss design; the title-level claim is not at stake, so low priority |
| C11 Error vs noise is model-dependent (Gemma 2 worse, Gemma 3 better) | S5', S30 | moderate | CE on generic text, not on tasks; the sign flip is unexplained |
| C12 Switching carries most of the difference; thresholds explain part of gain | S26, S35 | qualified | The no-threshold counterfactual is a dense ReLU decode (overshoots on Gemma 3); thr<p> is broken at L13 (S42) |
| C13 Mid-depth drop is shared with PCA; the level is SAE-specific | S28, S36 | qualified | PCA is not FVU-matched to the SAE |
| C14 Label-free low-rank error subspace repairs | R9, S32 | strong (negative) | Fine as stated |
| C15, C16 Binding / magnitude blind spots; multilingual | R1, R2, S6' | C15 refuted; C16 weak | Not in the paper's thesis; cut from the paper |
| C17 Along U: aligned but attenuated; gamma_U tracks capture | S43, S44 | weak (PENDING) | gamma_U is nearly capture's linear part (decomposition, not prediction); OT breaks it; rho CIs are 0.5-1.0 wide on 8 layers |
| C18 The lost information is sub-threshold | S42 | pending, currently unsupported | zlin void (z affine in x); thr<p> broken; slin not yet run |

Overall: the paper's central object, lin, has a weak null (rlin floored by CE) and a possibly general mechanism (CE and FVU gain). Fix that before any other claim.

## 3. What is missing, and candidates ranked by (value to paper) / (cost)

Value means how much it moves a skeptical reviewer on the claim it targets. Cost is GPU-hours (estimate).

| rank | candidate | claims strengthened | design (cells, add-ons, conditions) | GPU-h | risk it fails |
|---|---|---|---|---|---|
| 1 | **lin controls on existing cells**: (i) lin rank curve, low-rank ridge at k = 8, 32, 128, 512, full; (ii) lin on shuffled-token x; (iii) a CE-matched non-x repair (dictionary rescaled or KL-ft to the same CE drop); (iv) rlin re-scaled to match CE | C7, C8, C18 | P50 Gemma 3 L7-22 PC/OT/IOI; P51/P52 Gemma 2 RS L18, PC L12; add-ons only, no new dictionaries | 4-6 | Low-rank lin repairs at k <= 32 (would overturn C8 and be a finding, not a failure); the CE-matched control closes as much as lin (would kill C7 as stated) |
| 2 | **Generic-domain generalisation of lin**: fit lin on three corpora (web, code, dialogue or math), evaluate on task pairs | C7 (not a property of the fitting corpus) | Same cells as (1) for 4 layers; three ridge fits per cell | 2-3 | lin fitted on code does not transfer: informative, but it weakens the "generic text" framing |
| 3 | **Batch 6 as planned**: oracle scaling along U (s = 1 ... 3) and slin, plus GP along-U rows | C17, C18, C5 | P60 Gemma 3, P61 Gemma 2, 3 seeds, 3 tasks; pre-set rules in NEXT_BATCH6_PLAN | 10-14 | scaling overshoots (rule handles it); slin is empty if sub-threshold z are tiny (report as X) |
| 4 | **Second causal estimator**: a probe- or diff-of-means-defined subspace with an interchange intervention, rank-matched to 8, its own held-out IIA gate before any capture | C1, C2, C17 (estimator robustness, the reviewer's first ask) | Gemma 3 L7-22, 3 tasks, 2-3 seeds of the probe fit; only directions with held-out IIA >= 0.5 are scored | 8-12 | A probe direction is not causal, so capture on it is not defined: if IIA gates fail the candidate is dead; then state the limitation |
| 5 | **n_test 150 -> 450 on key cells only** (Gemma 3 L13, L15, L17 PC/OT; Gemma 2 RS L18, PC L12, PC L24) | C2, C3 (narrower CIs), C7 CIs | six cells, all add-ons already defined | 6-10 | Low. Effects are large where the claims rest; matters mainly for the weak cells |
| 6 | **Second dictionary family, lin ladder only** (Gemma 3 transcoder from the P12 pilot, 2-3 layers, 3 tasks) | C7 generality, C2 (family) | Ladder rungs plain / lin / rlin / clin at the MLP input site, one seed | 12-18 | Site mismatch: a transcoder's input is the MLP input, not the residual, so "codes vs x" changes meaning; the P12 result that crosscoders are worst (S7) predicts lin may fail for reasons unrelated to the claim |
| 7 | **Downstream utility test** (an SAE-based circuit or steering result with and without a linear skip) | significance: "so what" | One existing IOI or PC circuit on Gemma 2, attribution or patching, with and without lin | 10-15 (new pipeline) | Effect may be invisible; a skip makes the SAE an error node, so reviewers may say the test is not about SAEs |
| 8 | **Larger model** (Gemma 3 4B, 2 layers x 1 task) | significance, C2 generality | Gemma Scope 2 4B SAEs if available, DAS rank 8 | 25-35 | 4B in bf16 plus DAS grads on 11 GB cards: OOM likely; SAE availability unchecked; scope creep |
| 9 | **New task family** | significance | New causal task, DAS, capability filter | 20+ | Gemma 3 1B is at chance on running sum (S14): the capability filter may fail |
| 10 | **Oracle scaling on all 26 layers** | C17 | Full layer sweep | 20+ | Already covered by candidate 3 at the dip layers; low marginal value |

Value/cost ranking: (1) lin controls, (2) domain generalisation, (3) batch 6, (4) second estimator, (5) n = 450 on key cells, (6) transcoder ladder, (7) downstream utility, (8) larger model, (9) new tasks, (10) full oracle sweep.

## 4. Recommended single final box

Name: batch 6b (replaces the batch-6 job; it contains batch 6). Budget: 40 GPU-h total, about 10 h wall on 4 GPUs (12 h with slack). Items and budget:

1. Batch 6 as planned (candidate 3): P60 / P61 oracle scaling, slin, GP along-U rows. ~14 GPU-h.
2. lin controls (candidate 1) on the same cells: rank curve k = 8 / 32 / 128 / 512 / full, shuffled-token x, CE-matched non-x repair, rlin re-scaled to CE. ~6 GPU-h.
3. lin domain generalisation (candidate 2), three corpora, four layers. ~3 GPU-h.
4. Second estimator (candidate 4), Gemma 3 only, four layers, three tasks, with the IIA gate. ~8 GPU-h.
5. n = 450 on six key cells (candidate 5). ~8 GPU-h.
Sum ~39 GPU-h.

Pre-set rules to write down before the run:
- lin rank curve: if low-rank lin at k <= 32 closes >= 0.5 of the gap in >= 2 of 3 tasks, C8 becomes "high-rank for the dictionary's codes, low-rank for x" and C8 is rewritten. If it closes < 0.15 at k <= 32 and full-rank lin closes >= 0.5, C8 stands.
- CE-matched control: if a CE-matched non-x repair closes >= 0.5 of what lin closes, C7 is downgraded to "fidelity gain", and the paper's title cannot say "information".
- Domain generalisation: lin fitted on code / dialogue keeps >= 0.7 of its closure, the "generic text" phrasing stands.
- Second estimator: if the IIA gate fails for the probe subspaces, report C1 as DAS-only and say so in limitations.
- n = 450: the CI width of C2 dip depth must fall below 0.1 on every key cell, or C2 is reported with the wider CI.

Not in the box: transcoder ladder (candidate 6), downstream utility (candidate 7), larger model (candidate 8), new tasks (candidate 9). Name them as the next step and say so in limitations rather than run them with 40 GPU-h. Note: the transcoder ladder would be the strongest addition if its cost were under ~10 h, because "SAE-specific" is the most likely reviewer complaint after the lin null.

## 5. Inconsistencies found in the docs

1. C3 is marked SUPPORTED (negative), but S18', S27 and S37 all say effective n ~6-13 and CIs span 0. Downgrade to weak.
2. C7 cites S31 for the "50 of 58 cells" count; that count is in S40 (batch 5). S31 is the batch-4 result for Gemma 3 L7-22 and Gemma 2 RS / PC only.
3. C7 is marked SUPPORTED while S41 shows lin also improves CE and FVU, and rlin is not CE-matched. The ledger's own objection list names "mechanical lin" but the status does not reflect it.
4. C17's rho values (0.92 / 0.97 / 0.93 / 0.90) are given without the CI. S43 gives 0.93 [0.63, 1.0] and 0.90 [0.50, 1.0] for Gemma 3, and 0.92 [0.89, 0.98] for Gemma 2. These are 8-layer statistics and the Gemma 3 CIs are wide.
5. C4 says the deficit is generic; S24 is contradicted by OT (rho -0.62). The ledger marks it QUALIFIED, which is right, but the paper plan's contribution 3 still says "generic".
6. The PAPER_PLAN title ("below the threshold") conflicts with the state of C18 (pending, currently unsupported). The plan says not to use the clause unless slin says so; keep that rule.
7. C9 is marked SUPPORTED for a gain of +0.02-0.05 on two tasks with one seed pair. Use QUALIFIED.
8. A2 lists "fit / test pair disjointness not verified" as open. C1 says the disjointness is "asserted in code (stage 3)". An assert is not an independent check. Add a check on the saved pair ids before submission.
9. The CE-matched comparison already in the data (KL-ft CE -27 % giving +0.02-0.05 capture, versus lin CE -40 % giving +0.35) is the best existing evidence for C7, and it is not written up as a comparison. Put it in the paper.
10. The statement "task agreement is not replication over dictionaries" (A2) conflicts with the framing of S38 ("depth, not task, decides"). S38 is a variance decomposition on one dictionary per layer and should be presented as such.

## 6. Bottom line for the area chair

As the ledger stands, the paper would be read as: a negative result about one SAE family on two small models, one interesting positive result (lin) with a weak null, and an unfinished mechanism. The batch-6 box as written does not fix the lin null. Batch 6b, with the lin controls and the second estimator, is the smallest change that makes C7 defensible. If the CE-matched control closes most of lin's gap, the paper should become the atlas-plus-negatives fallback title, which the plan already has.
