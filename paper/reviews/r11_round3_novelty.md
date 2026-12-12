# R11 round-3 novelty check (2026-12-12)

Reading depth: arXiv HTML versions read for 2610.26489 (first ~100k of 205k chars), 2610.15850, 2611.00606, 2607.24645 (first ~100k chars each; appendices not read). 2607.12166 and 2607.20596: abstract page only (plus a search snippet for 2607.12166). Summaries below come from a fetch-and-summarise tool, so quotes are as relayed, not checked against the PDFs.

## Per-paper verdicts

**2610.26489 Zhang et al., Strength Controls (Gemma-2-9B-it L20 131k, Gemma-2-2B L12, Llama-3.1-8B Llama Scope).** Overlap on "strength matters", no scoop. Passage: "Comparing interventions therefore requires a strength control specifying what is held equal across patches"; scaling coefficient alpha searched in [0,2] and a "strength budgets" analysis varies target KL. The patch adds a decoded feature-group difference to the native activation, keeping "the recipient's other features and reconstruction residual". It compares alternative SAE codes (NNLS refits vs encoder code), not reconstruction write-backs. It does not discuss shrinkage of small differences, thresholds, ridge or isotropic repair. Cite as the closest "strength is a confound" work; our contribution is a different object (a reconstruction write-back along a DAS subspace, with a jump-law step curve). No contradiction.

**2610.15850 Guo et al., Feature discovery scores (GPT-2, Gemma-2-2B/9B, Llama-3.1-8B).** Partial overlap, mostly supportive. Passages: "increasing the steering displacement... at five times that scale, the approximation breaks down for most pairs"; "The SAE encoder, including a discontinuous threshold such as JumpReLU, enters only through the edit"; interventions "keep the SAE error term". So first-order (small-step) validity and its breakdown at large steps is known for SAE steering. It does not study reconstruction write-back, a DAS subspace, or small differences being attenuated. Our step-size claim must be framed as about the reconstruction map, not about steering nonlinearity in general. Cite and distinguish.

**2611.00606 Li, Attribution graphs decided at the margin (Pythia-70M TopK).** Low overlap, one mild relevant item. Passages: selection-change share vs scaling factor ("0.19 to 0.25 at 0.9", zero at 1, "0.95 to 0.99 at 4"); patching "replaces the coefficients at layer 4 but keeps the reconstruction residual". It shows threshold/selection effects are step-size dependent, which supports our mechanism qualitatively, but in a different setting (feature-to-feature graphs, TopK). No scoop. Optional citation under the step-size mechanism.

**2607.12166 Bal (abstract only).** Not a scoop. Synthetic toy-model audit of feature recovery and "causal inertness"; mentions L1 shrinkage reproduction (Gao et al.). Cite at most in passing, or omit. Not read in full, so low confidence.

**2607.20596 Cho et al. (abstract only).** Not a scoop. Single-token feature zero-ablation across SAE families; GemmaScope features "causally anchored". Different question. Omit or one-line cite. Not read in full.

## Other 2026 work found
- **2607.24645 Hoang et al., FEGA** (read ~2/3). Patching convention: ablated reconstruction as baseline, "preserves the SAE reconstruction error" by re-adding it. Notes that comparing to the original activation "would additionally include SAE reconstruction error, confounding feature removal". Step size and shrinkage not addressed. Cite as the standard "error-preserving patch" convention that our full-write-back readout differs from.
- 2610.20139 (critical survey of SAEs in NLP): snippet only, not read. Could be cited for context; verify first.
- 2606.08365 (steering side effects, GPT-2), 2610.38067 (error prediction vs causal influence, Gemma Scope 2 on Gemma 3 1B/4B, search snippet only): peripheral. 2610.38067 is a Gemma Scope 2 user; could be cited as use of the same dictionaries.
- Searches for 2026 work on SAE dark matter plus causal evaluation, patching through reconstruction, or ridge/isotropic repair returned nothing. Absence in a handful of web searches is weak evidence; run an arXiv listing search before submission.
- No Gemma Scope 2 evaluation paper beyond the DeepMind technical report was found.

## Honest novelty assessment
No 2026 paper I found scoops the claims. The nearest threat is Zhang et al. plus Guo et al. in combination: a reviewer can say "strength dependence and JumpReLU/threshold nonlinearity in SAE interventions are known". What remains ours: (i) causal capture of a DAS-subspace effect through the reconstruction, (ii) the thresholded jump-law step curve, (iii) the ridge-on-x and isotropic repair contrast, and (iv) band non-specificity. A knowledgeable reviewer would likely call it a solid, narrow empirical contribution: novel as a measurement and diagnosis, incremental in concept (shrinkage is known from Wright and Sharkey, linear predictability from Engels, strength confounds from Zhang). The risks are the claim "to our knowledge step-size dependence has not been shown", which is now weaker (Guo, Li show step dependence for other interventions; soften to "for reconstruction write-backs of a subspace difference"), and that the isotropic repair looks expected (our text already says so). Expect "moderate novelty, good rigor" rather than a strong-novelty rating.

## Rewritten Related work (LaTeX)

```latex
\section{Related work}
\paragraph{SAE error and shrinkage.} \citet{engels2025dark} show SAE error is large and partly linearly predictable from $x$ (their linear-error estimator is our \lin) but that the nonlinear part drives the cross-entropy increase; we measure a causal variable and find the linear-from-$x$ part restores it, a different quantity. \citet{gurnee2024pathological} shows reconstruction error is more damaging than norm-matched noise and not explained by norm shrinkage. \citet{wright2024suppression} study feature suppression in L1 SAEs and relate fine-tuning to regression dilution; our dilution account concerns a different object, the slope of $\hat x$ on $x$ along a causal subspace, and adds the thresholded step-size law. Gated, JumpReLU, TopK and BatchTopK variants reduce magnitude shrinkage of active latents \citep{rajamanoharan2024gated,rajamanoharan2024jumping,gao2024scaling,bussmann2024batchtopk}.
\paragraph{Intervention strength.} Strength is a known confound in SAE interventions. \citet{zhang2026strength} show that comparing patches across SAE codes requires a strength control (norm matching or KL calibration) and patch feature-group differences on top of the native residual. \citet{guo2026discovery} show first-order intervention attribution tracks small steering steps and breaks down at larger ones, with the JumpReLU threshold entering through the edit, and \citet{li2026margin} show that top-$k$ selection changes depend on the scaling factor. These works study the effect of an edit; we study what a \emph{reconstruction write-back} does to a small causal difference along a DAS subspace, and show a step-size curve with a thresholded onset that ridge-on-$x$ and isotropic readouts remove. Error-preserving patches \citep{hoang2026fega} avoid the issue by re-adding the original error; our full write-back readout does not.
\paragraph{Causal evaluation.} Interchange interventions and DAS \citep{geiger2023das} underlie MIB \citep{mueller2025mib}; SAEBench \citep{karvonen2025saebench} and \citet{makelov2025principled} evaluate SAEs by proxy and supervised criteria; \citet{makelov2024subspace} warn that subspace patches can act through dormant pathways, so we report capture of the \emph{DAS-subspace effect} and its seed stability.
\paragraph{Skips and other dictionaries.} Skip transcoders add an affine skip from MLP input to output \citep{paulo2025transcoders}; Gemma Scope~2 ships transcoders and Matryoshka-trained residual SAEs \citep{bussmann2025matryoshka,mcdougall2025gemmascope2}. Our residual SAEs have no skip and we do not propose one: \texttt{isot} is the readout a skip would add, so the isotropy result is expected rather than surprising. Crosscoders \citep{minder2025crosscoders} are adjacent.
```

## New BibTeX (all fetched via arXiv HTML; read status noted)

```bibtex
@misc{zhang2026strength, % READ (intro/method/results, first half)
  title = {Strength Controls Change How Interventions Compare Across Sparse Autoencoder Codes},
  author = {Zhang, Jinchen and Liu, Zheyuan and Zhu, Yihan and Jiang, Meng},
  year = {2026}, eprint = {2610.26489}, archiveprefix = {arXiv}}
@misc{guo2026discovery, % READ (first half)
  title = {What Do Sparse Autoencoder Feature Discovery Scores Identify? From Activations to Interventions},
  author = {Guo, Yifeng and Li, Yanran and Chen, Xiang},
  year = {2026}, eprint = {2610.15850}, archiveprefix = {arXiv}}
@misc{li2026margin, % READ (first half)
  title = {Sparse Autoencoder Attribution Graphs Are Decided at the Margin},
  author = {Li, Karl},
  year = {2026}, eprint = {2611.00606}, archiveprefix = {arXiv}}
@misc{hoang2026fega, % READ (first 2/3)
  title = {Sparse Autoencoders Encode Both Concepts and Functions: The Downstream Geometry of Feature Effects},
  author = {Hoang, Phu Gia and Chatterjee, Anwoy and Chakraborty, Tanmoy and Gurevych, Iryna and Dutta, Subhabrata},
  year = {2026}, eprint = {2607.24645}, archiveprefix = {arXiv}}
% ABSTRACT ONLY, not recommended to cite: 2607.12166 (Bal), 2607.20596 (Cho et al.), 2610.20139, 2606.08365, 2610.38067
```
