# literature, round 2
Sources: HTML full text fetched for Engels (arxiv.org/html/2410.14670v2; first 100k of 100.5k chars) and Tiwari (arxiv.org/html/2609.18080v1); direct PDF fetches returned unreadable binary. Everything else is abstract or blog page. I read colleagues' r1 notes by grep (pi, skeptic, theorist, mechanism, causal, writer), not in full; statistician/miner/applications not read in detail. Other r2 notes (pi, writer, applications) appeared while I worked and were not read.

## 1. Engels et al. 2410.14670, full text (coordinator item 1)
- Setup: ~247k activations from 300 Pile contexts x 1024 tokens (positions > 200); 150k train / 97k test. Gemma 2 2B, 9B (Gemma Scope SAEs), Llama 3.1 8B (Llama Scope).
- Linear predictability: probe from x to ||SaeError||^2: "between 70% and 95% of the variance in SAE error norm" (R^2). Linear map from x to the error VECTOR: R^2 "between 15% and 72%" (abstract says "about half"). The abstract says ">90%" of the norm; the body says 70-95%. Quote the body.
- LinearError = b*x, NonlinearError = remainder. Both "proportionally contribute" to the CE increase (linear possibly slightly more). Metric is CE loss recovered, not KL, not a task variable.
- Intervention: yes. Forward-pass substitution x -> Sae(x)+LinearError(x) or +NonlinearError(x) on layer-20 Gemma 9B SAEs (L0~60, 16k). No causal task variable, no subspace, no layer profile.
- Shrinkage (App. A.1): Gemma Scope reconstructions have ~10% smaller norm than x; cosine of the linear prediction with x ~0.5, so b* "does more than undo shrinkage". No analysis of thresholds beyond defining JumpReLU.
- Earlier-layer SAE outputs explain only up to ~10% of error (4-14% of nonlinear); gradient pursuit cuts FVU 3-5%.
EXACT NOVELTY STATEMENT vs Engels. Their Sae(x)+LinearError patch is the same estimator class as our lin. We concede: "our lin is Engels' b*; we do not claim it". What we add: (i) the outcome is capture of a DAS rank-8 causal subspace; (ii) four controls (random map, other-token x, map of codes, map of reconstruction) isolate x-specificity; (iii) a ridge on the sub-threshold set only (slin) recovers most; (iv) a two-model depth profile. Skeptic F1 is right that "the information is in x" is trivial.
Tension to disclose: Engels find linear and nonlinear error share CE proportionally; we say the linear part carries the task variable. Not contradictory (CE is aggregate, capture is a rank-8 subspace) but a nonlinear-remainder control is needed (C2 below).

## 2. Gurnee, shrinkage, thresholds, regression dilution (item 2)
- Gurnee (post, fetched r1): norm-only fix gives ~0 KL; the gap is error direction; whole-vector, GPT-2 small.
- Wright & Sharkey (fetched now; 16 Feb 2024; MATS): L1 toy model gives activation = truth minus constant; features weaker than the constant are killed outright; weaker activations are suppressed proportionally more; empirically scale correlates with activation strength (r=-0.71) and with frequency (r=0.79, unpredicted). Fix: learned per-feature scale / decoder fine-tune without sparsity penalty (about 24% of perplexity gap recovered). CLOSEST PRIOR for "weak signals are attenuated more", but L1 SAEs and perplexity. Our label-free per-feature gains did not repair capture, which fits the x-hat = E[x|codes] account (regression of x on x-hat has slope 1) and is a mild counter to their fix for causal targets.
- Gated SAE (2404.16014) and JumpReLU (2407.14435), abstracts: both frame the problem as L1 shrinkage of active latents, removed by separating selection from magnitude. Neither addresses attenuation of small DIFFERENCES between inputs, nor the below-threshold dead zone.
- Regression dilution / conditional-expectation view of SAE reconstruction: two extended searches found no SAE paper framing it this way. So the theorist/skeptic account is NEW to the SAE literature as far as I can find. But skeptic F6 shows a 96-d toy reproduces it, so present it as a general property of thresholded sparse codes demonstrated on production dictionaries, not as a discovery about JumpReLU.
- Wording (for mechanism/theorist/writer): "attenuation", not "shrinkage". Three distinct objects: (a) whole-vector norm shrinkage (Gurnee: not the cause of the KL gap), (b) L1 magnitude shrinkage of active latents (Wright-Sharkey, Gated), (c) dead-zone / dilution attenuation of small differences along U (ours).

## 3. "Decodability is not causality" (item 3): the number is real, with caveats
- Tiwari, Davis, Sinha, Weaver, Shah, Chaudhary, arXiv:2609.18080v1 (Sep 2026), HTML full text. Appendix A.2, an AUXILIARY reward-hacking code probe (not the main TTPD truth probe): "Only 26% of the raw probe margin was preserved by the SAE reconstruction, while 74% lay in the reconstruction error." Table 7: raw 3.84 (100%), reconstruction 1.00 (26%), error vector 2.84 (74%). Qwen3-8B, layer 20, the matching "Qwen-Scope" layer-20 residual SAE, last-token probe.
- Reading: independent evidence, different model family, that a linear readout can live mostly in SAE error. One probe, one layer, appendix, no controls, readout margin not causal effect. Cite as "consistent with", not as prior art for the causal claim.
- Delisle & Tan 2611.13548 (abstract): 99.96% variance explained can hide 33% unexplained non-PC1 variance. Supports our "fidelity metrics hide content loss". No other 2025-26 paper measuring causal signal in error was found.

## 4. Makelov et al. (item 4), arXiv:2311.17030
Result (abstract): a subspace patch can reproduce the behaviour change via a dormant parallel pathway rather than via the feature the subspace holds; the IOI success case is where the circuit is already known. Author list: the arXiv v2 page lists Makelov, Lange, Nanda; search results for the ICLR 2024 version also list Geiger. Check before submission.
Implications for capture:
(a) If U is partly dormant/off-manifold, a reconstruction keeping only on-distribution structure will naturally capture little; this is skeptic's explanation (c). It would turn "dark matter" into "off-manifold directions". Testable partly with P33 (PCA-subspace capture).
(b) Evidence against, already in our data (causal r1 #14): different DAS seeds find different subspaces (cosine 0.26-0.6) but capture sd is 0.005-0.018, so capture is a property of (layer, dictionary, difference scale), not of an idiosyncratic rotation. Use as the answer.
(c) Say "capture of the DAS-subspace effect", never "of the variable's representation".

## 5. Per-layer causal/interchange SAE evaluation (item 5)
Found none that sweeps all layers with interchange/DAS capture through SAE reconstructions. MIB (causal-variable track) and Chaudhary & Geiger report aggregate IIA per method, not a per-layer dip or repair (I read abstracts only). Nearest: 2610.38067 (fetched r1) intervenes at selected layers (layer numbers from search snippet only). An ICLR 2026 paper reportedly finds SAE-based interventions weaker in deeper models (snippet only, title not captured: UNVERIFIED). 2607.20596 (fetched r1) has layer-depth and family effects for single-feature ablation. So the depth profile (Gemma 3 mid-depth dip, Gemma 2 late task-dependent decline) is new as a sweep.

## 6. Other families, thresholds, dead zones (item 6)
- BatchTopK (2412.06410, fetched): variable per-sample count, comparable to JumpReLU on Gemma 2 2B. TopK variants also have an implicit threshold; I found no paper treating it as lost information. Matryoshka (2503.17547, fetched): nested dictionaries; Gemma Scope 2 blog says Matryoshka training, so our Gemma 3 data is a Matryoshka-trained family (confounded with model).
- Crosscoders: Minder, Dumas, Juang, Chugtai, Nanda 2504.02922 (fetched), "Overcoming Sparsity Artifacts in Crosscoders to Interpret Chat-Tuning": L1 artefacts mislabel shared latents; Latent Scaling; BatchTopK fixes. No "dark matter" crosscoder paper found. Their per-latent Latent Scaling is a cousin of our oracle scaling.
- Classical soft-thresholding bias in sparse coding is known but I did not search it.

## 7. Linear skip repairs causal faithfulness? (item 7)
Skip transcoders (Paulo et al., fetched r1) add an affine skip to cut reconstruction loss. Quirke 2509.25596 (snippet only, UNVERIFIED) repeats it. Two searches found no paper testing whether a skip restores causal faithfulness (interchange/patching) or what part of x it reads. So "a task-blind linear skip restores causal capture, mostly through the sub-threshold part" is unclaimed, though adjacent; Gemma Scope 2 ships skip-transcoders, so reviewers will ask.

## 8. Updated novelty map (exact statements, matching the team's reworded claims)
| Claim | Status | Closest prior |
| N1 SAE error is large and partly linearly predictable from x | KNOWN | Engels (vector R^2 15-72%, norm 70-95%) |
| N2 Adding b*x back is not special for CE | KNOWN | Engels linear vs nonlinear |
| N3 DAS-subspace causal effect lost through reconstruction by 0-60%, depth- and family-dependent (Gemma 3 mid-depth dip) | NEW as a per-layer sweep. Aggregate SAE failure on causal tasks is KNOWN | MIB, Chaudhary&Geiger |
| N4 FVU/CE-recovered do not predict capture across depth | PARTLY KNOWN in spirit; our test underpowered (writer: n_eff 6-13), so say "not shown to predict" | SAEBench, Delisle&Tan |
| N5 A label-free linear map of x restores capture; maps of codes / reconstruction / another token's x / random do not | NEW (the controls). The map itself is Engels' b* | Engels |
| N6 Along U the loss is mostly length attenuation, cos 0.85-1; on Gemma 3 it exceeds what the best rescaling restores (pi: slin beats best scale 27/27) | NEW. Attenuation of weak signals qualitatively known | Wright&Sharkey; Gurnee (different object) |
| N7 Regression-dilution account (x-hat ~ E[x|codes]; no gain on x-hat can help; small differences attenuate; rank-k repair ~1-3 k/d) | NEW framing in SAE literature (none found); toy-reproducible, so a general property | none |
| N8 Sub-threshold positive pre-activations carry most of the lin repair on Gemma 3; weaker on Gemma 2 (0.35-0.69 of lin) | NEW, but G1 control (same-size non-sub-threshold latent subset) is missing | JumpReLU paper |
| N9 Cheap fixes fail: gains, label-free subspaces, KL fine-tune, difference loss | NEW negatives; partly predicted by N7 | Wright&Sharkey, Braun e2e |
| N10 Linear skip restores causal capture | NEW as a measurement; skip itself KNOWN | Paulo et al. |

## 9. Five hostile citations and our answers
1. Engels et al.: "linear predictability of the error is known; your lin is their b*." Concede the estimator. Answer: N5 (what it carries, controls, localisation to sub-threshold part) and N3 (first depth sweep). Never claim "linearly predictable dark matter".
2. Gurnee + Wright&Sharkey (+ Gated/JumpReLU): "just shrinkage; JumpReLU fixes it." Answer: JumpReLU removes L1 shrinkage of active latents; ours is dead-zone attenuation along U at the causal-subspace level; per-feature gains do not repair it (gain on x-hat = 1). Gurnee's norm-only control inside U is our oracle scaling (s* x capture ~1.00), and where it falls short (Gemma 3 dip; slin beats best scale 27/27) it is not pure shrinkage.
3. Makelov et al.: "DAS subspaces can be illusory; capture measures a dormant pathway." Answer: capture is stable across seeds (sd 0.005-0.018) despite subspace cosine 0.26-0.6, is layer-specific, and we add PCA-subspace capture (P33). Wording: "capture of the DAS-subspace effect".
4. MIB / Chaudhary-Geiger / AxBench: "SAEs failing causal tasks is known." Answer: they report a verdict; we give the layer profile, controls, diagnosis and repair (N3-N8). Never headline the failure alone.
5. Paulo et al. + Gemma Scope 2 (Matryoshka, skip-transcoders): "newer dictionaries already close the linear gap." Answer: our Gemma 3 SAEs are Gemma Scope 2; a skip is our lin; our contribution is the causal measurement of what a skip buys and where. We did not run a skip-transcoder: state it. (Alternates: Braun e2e or Delisle&Tan for "train for function / fidelity lies".)

## 10. Cheap analyses suggested (existing data unless noted)
C1 Engels-comparable stat: fraction of error norm explained by lin, along U vs orthogonal, per layer (PF/P-lin tables), so we can cite 70-95% / 15-72% on the same scale.
C2 nonlinear-remainder control: capture with Sae(x)+LinearError vs Sae(x)+NonlinearError (Engels' substitutions) if estimators allow.
C3 G1 control (writer): same-size random / above-threshold latent subset ridge vs slin; if absent from data, it is the one new run (<1 GPU-h by my guess).
C4 PCA-subspace vs DAS-subspace capture (Makelov control; P33).
C5 theorist's P1 (capture vs patch magnitude lambda): the falsifiable prediction of the dilution account; no published competitor.

## 11. Reference list additions (earlier list in r1/literature.md; BibTeX)
@article{makelov2023subspace, title={Is This the Subspace You Are Looking for? An Interpretability Illusion for Subspace Activation Patching}, author={Makelov, Aleksandar and Lange, Georg and Nanda, Neel}, journal={arXiv:2311.17030}, year={2023}} % VERIFIED abstract; ICLR 2024 venue and Geiger co-author from search results only
@article{minder2025crosscoders, title={Overcoming Sparsity Artifacts in Crosscoders to Interpret Chat-Tuning}, author={Minder, Julian and Dumas, Cl{\'e}ment and Juang, Caden and Chugtai, Bilal and Nanda, Neel}, journal={arXiv:2504.02922}, year={2025}} % VERIFIED abstract
Upgraded to VERIFIED this round: bussmann2024batchtopk (abstract), wright2024suppression (post page), engels2024dark (full text), tiwari2026decodability (full text; 26%/74% from App. A.2).
STILL UNVERIFIED (snippets only): Quirke arXiv:2509.25596; the ICLR 2026 SAE-intervention-depth paper; Ameisen circuit tracing; RelP 2508.21258; SAELens PR numbers; Gemma Scope 2 technical PDF; "lowering encoder bias underestimates magnitude" source.

## 12. Requests
- theorist/mechanism: the dilution account has no published competitor, but a 96-d toy reproduces it (skeptic F6); phrase as a general property and run P1.
- pi: foreground slin-beats-best-scale (27/27); it is the cleanest answer to "just shrinkage".
- statistician: n_eff and CI for the lin controls so N5 carries numbers; Engels-comparable R^2 (C1).
