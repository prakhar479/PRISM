# writer, round 1: how this becomes an A*-tier paper
(No new computations; all numbers are copied from docs/THE_STORY.md, CLAIMS_LEDGER.md, CAPTIONS.md, audit/reviewer.md, audit/literature.md. I viewed figs 01, 09, 15, 17, 19. Literature items are as graded in audit/literature.md: mostly UNVERIFIED snippets.)

## 0. Verdict up front
The data is rich but the story as written (7 findings, 22 figures) is a *catalogue*. A* papers have ONE sentence a reviewer can repeat. The single most defensible, most surprising sentence we have is:

  "A JumpReLU SAE keeps the right direction of a task's causal variable but at 1/capture of its size, and the missing part is not in the dictionary (codes, reconstruction) nor low-rank, but sits in the encoder's sub-threshold pre-activations, readable from x."

Everything else (fidelity-doesn't-predict, noise protocol, PCA, KL-ft, diff-loss) is supporting or appendix. Be ruthless.

## 1. Three candidate framings

### F1 (the mechanism paper): "What the Threshold Throws Away"
Title: *What the Threshold Throws Away: Causal Information Lost by JumpReLU SAEs Sits Below the Jump, in High Rank*
Abstract (5 lines):
1. We introduce causal capture: the fraction of a task's DAS-identified causal effect that survives when only an SAE's reconstruction of the causal subspace is written back.
2. On Gemma 2 2B and Gemma 3 1B, 5 tasks, every layer, capture is 0.4-1.0 and, on Gemma 3, collapses to 0.37-0.60 at layers 13-15; FVU/CE do not tell where.
3. Along the causal subspace the reconstruction is an aligned (cos 0.85-1.0) but shrunken copy; the shrink factor equals 1/capture (r = 0.95, 30 cells).
4. The lost part is not recoverable from codes or reconstruction (clin, linxh: negative), nor by any rank<=256 map, but a label-free ridge on only the sub-threshold pre-activations restores +0.14..0.52 capture; random-map and wrong-token controls give ~0.
5. Practical upshot: causal evaluation of SAEs needs capture, and a skip path over the dead zone is what repairs it.
Lead figure: Fig 17 (final ladder: lin, slin vs plin, rlin, rank-k) with a small inset of Fig 1 Gemma 3 (the dip). Better: a NEW 2-panel hero = (left) capture vs depth plain vs +slin, (right) the ladder bars.
Strength: mechanistic, controls are good, replicates on 2 models/3 dictionaries/refusal. Weakness: Engels et al. (UNVERIFIED beyond abstract: error ~half linearly predictable from x) is a close prior; "add a linear skip" is known (skip-transcoders, error nodes). Novelty must live in "causal subspace + the sub-threshold localisation + high rank + shrink law".

### F2 (the evaluation paper): "Fidelity is not Faithfulness: a Causal Atlas of SAE Reconstructions"
Title: *Reconstruct Well, Intervene Badly: A Layer-wise Causal Audit of Sparse Autoencoders*
Abstract: capture metric; atlas over depth/task/model/dictionary; Gemma 3 mid-depth dip vs Gemma 2 late decline; FVU, CE, relative error, generic difference gain fail to predict; plus a repair ladder as diagnosis. 
Lead figure: Fig 1 atlas (two panels) over Fig 15 (metrics fail).
Strength: broadly useful as benchmark; easy to read. Weakness: Fig 15's metric claim is UNDERPOWERED (all CIs span 0, effective n 6-13: "not shown null"), one dictionary family per model, 3 tasks share a dictionary per layer. A benchmark paper with a weak headline negative is a Weak Accept at best (MIB/SAEBench already occupy the space). Lowest novelty of the three; the "atlas" is a descriptive result.

### F3 (the law paper): "Pure Attenuation"
Title: *Sparse Dictionaries Shrink Causal Variables: A One-Parameter Law for What SAEs Lose*
Abstract: reconstructed U-component = aligned copy x (1/s*); s* = 1/capture; s* up to 2.5 at the dip; capture(s) near linear; shrink is task/depth specific (generic gain ~1); explains why gains fitted on text fail, why whole-difference stats mislead (energy outside U), and why object tracking looked perfect on the span (90% context rows) but fails on the answer token.
Lead figure: Fig 19 (scaling; the diagonal).
Strength: crisp, quantitative, and the answer-token OT story is a good "metric pitfall" tale. Weakness (serious): s* = 1/capture is close to tautological if capture is linear in scale through 0; the real content is only (a) cosine ~0.9 (aligned) and (b) linearity to s=3 (Fig 19 left is visibly concave above ~2: capture reaches 1.1-1.45 at s=3, not linear). The reviewer-audit already said gamma_U is "the linear part of capture: a decomposition, not a prediction". Not a paper on its own; it is Section 5 of F1.

### Ranking (honest)
| | novelty | significance | risk of rejection | comment |
|---|---|---|---|---|
| F1 mechanism | medium-high | medium-high | medium | best; needs the two fixes in section 4 |
| F2 audit | low-medium | medium | medium-high (crowded, weak headline) | fallback; its atlas becomes F1's Section 3 |
| F3 law | medium | low-medium alone | high (tautology objection) | merge into F1 |
Recommendation: F1, with the F2 atlas as its setup and the F3 law as the "why it looks the way it does" section. Do not run three papers in one: the story must be one chain: *measure -> locate -> localise -> repair*.

## 2. Outline for F1 (8-9 pages main)

Title, working: "What the Threshold Throws Away" (see names, section 6).

1. Introduction (1 p). Claim: SAEs that look fine by FVU/CE lose a depth-dependent 0-60% of the causal effect of a task variable; what is lost is not in the dictionary. Figure 1 = hero (see Fig list). Contributions in 4 bullets.
2. Setup (0.75 p). Capture and gap definitions; JumpReLU, dead zone; DAS rank 8 with held-out validity gate and 3 seeds; label-free add-ons fitted on pile10k. No figure; one tiny schematic would help (see add list: "write-back diagram").
   Claim: capture is well defined, reproducible (seed sd small; rank-1 DAS agrees, Spearman 0.8, Fig 21 in appendix).
3. The causal atlas (1.25 p) [Fig A = old Fig 1 +Fig 3 as inset bars]. Claim: Gemma 3 capture >=0.9 at L0-7 and 0.37-0.60 at L13-15 in all 3 tasks (21-35x seed sd), Gemma 2 declines to 0.58-0.78 at L20-24 and is more task-dependent (layer explains 57% vs 47%; task 6% vs 21%). Say frankly: one dictionary family per model; dip magnitude depends on task.
4. Fidelity is not a guide (0.5 p) [small Fig B = old Fig 15, or fold into text/table]. Claim only: within a layer FVU/relative error order dictionaries (rho -0.86); across depth no metric beats chance at n_eff 6-13 (underpowered). Keep it short, hedged: it is the "so what" for readers, not a pillar.
5. What is lost: an attenuated copy (1.25 p) [Fig C = Fig 6 + Fig 19 left, merged; Fig 7/22 to appendix with one sentence]. Claim: along U, cos 0.85-1.0, length 0.3-0.9; rescaling the U-component by s restores capture; s* tracks 1/capture (r = .95); s* = 2.5 at the Gemma 3 dip. Honest framing: this is a *description of the symptom*, not a mechanism; OT needs the answer token (cosine 0.43, gain 0.31 at L15). Also: whole-difference length ~1 but cos 0.55-0.7 (energy lives outside U), so classic metrics mislead.
6. Where it lives: the information ladder (2 p) [Fig D = final ladder, THE central figure; Fig E = lin by layer + CE-vs-capture panel]. Claims, in this order: (i) lin (ridge on x, label-free) +0.12..0.52 (54 cells, all CIs >0; 46 >0.15); (ii) not mechanical: rlin ~0, plin (another token's x) <=0.05, and per-nat-of-CE lin buys ~4.4 capture vs 0.3-2 for KL-ft; (iii) not recoverable from what the dictionary keeps: clin, linxh negative (-0.02..-0.20, significant); (iv) high-rank: rank 256 recovers 10-35%; oracle top-variance k<=128 closes ~0 (Fig 11 -> appendix or inset); (v) sub-threshold: slin = lin on Gemma 3 (+0.14..0.52, CE better than lin), half to two-thirds on Gemma 2.
7. Nothing cheap fixes it (0.5 p) [table, no figure: label-free subspaces, gains, MSE/KL fine-tune, difference loss]. Claim: closure 0.00-0.06 for k<=32 (inside random null), gains ~1, KL-ft +0.02-0.05 (at the replicate floor), diff-loss worse. One table (from T14/T15/R9/R10).
8. Discussion/limitations (0.5 p). Two small models, one family, DAS, n~150, lin/slin not sparse SAEs; what to do (report capture; learn a dead-zone skip/transcoder with a sparse penalty).
Appendix: noise protocol (Fig 14), placebo (Fig 16), switching latents (Fig 12), pair diffuseness (Fig 4), estimators (Fig 21), PCA, per-cell tables.

## 3. The surprise / hook (how to build the intro)
The counter-intuition ladder (each rung overturns an expectation the reader holds):
 1. Expectation: if an SAE reconstructs x at FVU ~0.1-0.2 and CE close to the original, the features hold what the model uses. Hook fact: at Gemma 3 layer 15 the features-only write-back carries 37-40% of the causal effect, and FVU/CE don't flag it.
 2. Expectation: the loss is "dark matter" in a special place: the answer-specific direction, a few pairs, a low-dim subspace, the binding/magnitude blind spots. Fact: it is generic (placebo = real at 8/13 layers), diffuse (median pair keeps 33-50%, <=16% of pairs keep 70%), high-rank (rank 256 gives <=35%), and our two original hypotheses (binding, magnitude) were refuted.
 3. Expectation: so it must be gone from the SAE: missing latents, wrong decoder. Fact: a map of the codes or of the reconstruction makes it WORSE; a ridge on x fixes it; a random map or the same map on another token's x does nothing.
 4. Punchline: the fix is "the thing the JumpReLU threshold zeroes": a ridge on only the sub-threshold positive pre-activations recovers as much as the full ridge on x on Gemma 3 (0.14-0.52 vs 0.25-0.52). The dictionary is not missing a feature; it is *turning off* features whose small pre-activations jointly carry the variable.
Intro structure: para 1 (practice: people patch with SAE reconstructions and reason about features) -> para 2 (the measurement, with the Gemma 3 L15 numbers) -> para 3 (what you'd expect and what we found, rungs 2-3 in two sentences) -> para 4 (punchline + the 1/capture rescaling) -> contributions + the honest limits sentence. The lead figure should show rung 1 and rung 4 in one image (plain vs +slin vs plin vs rlin on the capture-by-depth curve of Gemma 3).
CAUTION: the "sub-threshold" claim has a hole a reviewer will find (see gap G1). Do not put it in the title until it is closed or hedge ("sits largely below").

## 4. Gaps where reviewers ask "so what?" / "compared to what?" and what fills them
G1. "slin is just a ridge on a subset of linear functions of x; of course it works." (z = Wx+b is affine in x; slin keeps only the entries below threshold.) Needed: a control with the SAME number of latents chosen NOT as the sub-threshold set (random latent subset; top-|z| above-threshold latents). The ledger lists this as an unrun "one-line limitation". For the title claim it is the single most important missing control. Fill: PG/PF? NO: needs a ridge over cached pre-activations => needs the node-local caches => small GPU job (~2-4 GPU-h, add-on only, no new DAS). If not run, hedge the claim. Existing partial evidence: slin lowers CE more than lin (0.228 -> 0.122) and equals lin on Gemma 3; Gemma 2 only half to two-thirds.
G2. "lin is a linear skip, i.e. it reads x: known (skip-transcoders, error nodes, Engels)." Fill: the answer is already in the data and should be foregrounded: the new content is (a) what a skip buys in *causal* terms, (b) which part of x (dead zone), (c) rank. Cite Engels as the "linear predictability" prior and say we show the linear part carries the causal information; check carefully that Engels's nonlinear-remainder claim does not contradict slin (literature.md flags this).
G3. "Compared to what? Is a 40%-capture SAE worse than the obvious baseline?" Existing data: PCA baseline (T13; rank-256 reproduces the mid-drop, not the recovery; NOT fidelity matched) and neurons/hidden basis are not run. MIB (UNVERIFIED snippet) says SAE features do not beat hidden-basis dimensions. A "capture of a rank-matched PCA/identity-basis reconstruction" row in Fig 1 would give the reader a floor and ceiling. Fill: T13 exists; extend to Gemma 2 if possible without new compute (probably not). Use what exists and say it is not matched.
G4. "So what for practitioners?" There is no downstream use. Options with existing data only: (i) the recipe "report capture, add a dead-zone skip" supported by Fig 10 (per-nat-of-CE); (ii) KL-ft +0.02-0.05 vs lin +0.35 as proof that training for CE is the wrong objective; (iii) a *predictive* diagnostic: gain along U on the answer token tracks capture (Spearman .77-.83): a cheap label-light proxy of capture. That is the one *actionable* thing we can build from existing data. It needs a table with CIs (data in T08/T16/T21). A downstream circuit/steering test (reviewer's rank 7, 10-15 GPU-h) would be ideal but is new compute.
G5. "Why does capture dip at Gemma 3 L13-15, and not on Gemma 2?" We have description, not explanation. Existing data to attempt: P28 width x L0 grid, depth normalised 0.52-0.60, per-layer FVU, switch decomposition, along-U attenuation by layer (s* peaks at L15 for OT/PC, L13/L17 for IOI: non-monotone!). A reviewer will ask if it is the model (Gemma 3 local/global attention pattern: UNVERIFIED hypothesis, would need the layer-type schedule) or the dictionary (Gemma Scope 2 training). Cheap to state as an open question; fatal only if hidden. Teammates with the raw tables (stats/depth roles) could test: does dip location coincide with the layers where threshold-fraction sub-threshold mass is max? (P50/PG tables might hold per-layer fractions: please check.)
G6. "Is capture just a DAS artefact?" rank-1 DAS agrees (rho 0.8, mean |diff| 0.10), diff-of-means does not; a second causal estimator is the reviewer's #4 ask (8-12 GPU-h, may fail IIA gate). State the limitation prominently; do not hide Fig 21.
G7. "s* = 1/capture is tautological" (see F3). Fill: report the residual instead: capture(s) vs the linear prediction s*c for s in {1.25..3}: where does it depart? Data in T19. Reframe: the claim is "attenuation is task/depth specific and the direction is right (cos .85-1)", not the identity.
G8. n and generality: three tasks, one dictionary per layer shared among tasks (so tasks are not independent replications), 2 models, n~150 pairs. Be explicit; the strongest replication we have is the ladder (3 dictionaries, 2 models, refusal, 54+15 cells).
G9. Overshoot (capture to 1.27; lin overshoots at late layers: Fig 9 right shows 1.2-1.3 on both models). "lin restores capture to 1" is not accurate; say "to ~0.8-1.3 depending on layer", and note that the proportional law cap_after = 0.61 + 0.56 cap_before (n=58) means repair is partial at the worst cells (the dip L15 stays at 0.8). Do not oversell.
G10. Negative-result inflation: Fig 15 (fidelity metrics) is "not shown null"; present it as "no metric was a demonstrated predictor" never as "do not predict".

## 5. Figures: cut / merge / add (main text 5-6)
Main text (6):
 M1 HERO (NEW composite): Gemma 3 capture vs depth for PC/OT/IOI, plain (solid) vs +slin (dashed) vs +plin (dotted, hugging plain), with the Fig 17 ladder bars as a right panel. Built from T01/T03/T18 (do plain+lin by layer exist for slin? only at L13/15/17: so show lin by layer from Fig 9, and slin points at 3 layers). If slin-by-layer is missing, hero = Fig 9 left + Fig 17.
 M2 Atlas: old Fig 1 (both models), with Fig 3's variance bars as an inset.
 M3 Along-U: merge Fig 6 + Fig 19-left (+ middle panel diagonal) into one 3-panel figure: cosine/length by depth; capture vs scale; s* vs 1/capture.
 M4 Ladder (Fig 17, central; make rlin/plin same colour family = "controls", lin/slin = "reads x").
 M5 Cost-benefit: Fig 10 (capture per nat of CE) + Fig 18 rank curve as two panels: "not just a better reconstruction; not low-rank".
 M6 One panel of Fig 15 only if the main text keeps section 4; else move to appendix and use a sentence.
Table (main): "nothing cheap fixes it" (subspaces, gains, KL-ft, diff-loss; from T14/T15/R9/R10).
Cut to appendix: 02 (gap; merge as second row of Atlas), 03 (inset), 04, 05, 07 + 22 (merge: answer-token), 08 (superseded by 17), 11 (oracle, merge with 18 into one "rank" figure), 12, 13, 14, 16, 20, 21.
Merge: 07+22; 08 -> 17 (Fig 8 is redundant); 11+18; 09+10.
Add: (a) write-back schematic (what capture is: full vs features-only vs +add-on), 1 small TikZ; (b) NEW "capture(s) departure from linearity" (T19) or fold into M3; (c) slin-by-layer if data exist; (d) a per-cell forest plot (pair-bootstrap CIs for lin; T03b) as appendix.

## 6. Names
Phenomenon (pick one, use consistently):
 - "Causal attenuation" (descriptive, safe: matches the 1/capture law). My pick for the PHENOMENON.
 - "Dead-zone dark matter" / "dead-zone loss" (ties to Engels's 'dark matter' and the JumpReLU threshold; memorable, risks overclaiming before G1 is closed).
 - "Sub-threshold residue". Rejected: clunky.
 - "Causal dark matter" was used in the repo: keep as a subheading only; Engels owns "dark matter".
Metrics:
 - capture -> "causal capture C(U)" (keep; it is intuitive and already ratio-defined).
 - gap -> "feature-only gap".
 - s* -> "attenuation factor" alpha = 1/capture ("shrink factor").
 - gain along U on answer token -> "U-gain" or "answer-token gain" (the cheap proxy).
 - lin -> "linear skip", slin -> "dead-zone skip" (precisely: sub-threshold ridge, "SubZ"/"DZ-skip").
 - ladder -> "the information ladder" (good; keep: x > dead zone > codes/reconstruction).
Title candidates: "What the Threshold Throws Away"; "The Features Are Off, Not Missing: ..."; "Right Direction, Wrong Size: ..." (the along-U result, the most quotable); "Dead-Zone Dark Matter in JumpReLU SAEs".
My ranking: "Right Direction, Wrong Size" for catchiness (reader remembers) with subtitle carrying the dead zone; "What the Threshold Throws Away" if G1 is closed.

## 7. Requests / questions to named colleagues (roles unknown; use as labels)
 - stats/depth: bootstrap the proportional law (cap_after = 0.61 + 0.56 cap_before, n=58) with cell-clustered CIs and show where the line crosses 1 (is the repair incomplete at the worst cells?). Also T19: deviation from linearity of capture(s).
 - mechanism: can the per-layer sub-threshold mass (if in PG/PF tables) predict where the dip sits, and s*? That would turn description into explanation (G5).
 - skeptic/controls: draft the random-latent-subset control spec for slin (G1) and an estimate of GPU-h.
 - lit: verify Engels (full text: does 'nonlinear remainder' contradict slin?), the MIB baseline result, Gao 2406.04093 CE/NMSE claim, 2025-26 causal-capture work.

## 8. Claims for the paper with strength grade
 A. Capture by depth, 2 models, patterns differ: STRONG (descriptive), one dictionary family per model.
 B. Ladder: lin +0.12..0.52; rlin/plin ~0; clin/linxh negative: STRONG (replicated 54+15 cells, 3 dictionaries, refusal).
 C. High-rank: STRONG.
 D. Along-U aligned & attenuated, s* ~ 1/capture: MODERATE (descriptive, partly tautological; OT answer-token Gemma 3 only).
 E. Sub-threshold carries it: MODERATE on Gemma 3, WEAK-MODERATE on Gemma 2 until G1 control exists.
 F. Fidelity metrics don't predict: WEAK (underpowered).
 G. Nothing cheap fixes it: MODERATE (narrow negatives).

## 9. What would still be missing for A*
 1. G1 control (random / above-threshold latent subset ridge): the one experiment that changes the title; ~2-4 GPU-h add-on on 6-9 cells (needs the caches on the GPU boxes). 
 2. A downstream demonstration (SAE-based patching/steering/circuit with a dead-zone skip) so the "so what" is more than a recommendation: 10-15 GPU-h, new pipeline; high value for significance, only run if G1 passes.
 3. A second dictionary family at the dip (Gemma Scope 2 variants/transcoder; 12-18 GPU-h) or a third model size (25-35 GPU-h; risky). If neither, state as the principal limitation and lean on the 3 dictionaries already in the ladder.
 4. A theory paragraph: why would a threshold produce task-specific attenuation? A toy model (JumpReLU on a sum of near-threshold features; the expected loss of a small shared-direction signal ~ the mass of sub-threshold activations projected on U) would make the paper feel like a law instead of a catalogue; no compute, just derivation + one simulation on the cached pre-activation statistics. I'd assign this to the theory-minded colleague.
Honest bottom line: with G1 closed and the hero figure built, F1 is a credible ICML accept (Strong Accept needs the downstream demo or the explanation of the Gemma 3 dip). Without G1 the title must say "below the threshold, in high rank, readable from x" with hedges, and risk is a Weak Accept/Borderline.
