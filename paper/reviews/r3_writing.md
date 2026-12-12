# R3: writing / structure review of paper/main.tex (draft v0)

Basis: main.tex, appendix.tex, compiled main.pdf (29 pp. total; main text through Conclusion about 4.5 pp. plus Table 1 on p.2), and docs/BATCH7_RESULTS.md claim register v2. No paper files were edited.

## 0. Top findings
1. The paper is a measurement paper whose abstract reads like a lab notebook. It has 7 sentences, about 12 coined terms, and 3 numbers per sentence. A reader cannot tell after the abstract what is being measured, why it matters, and what the headline is.
2. The intro defines "capture" in one paragraph of dense notation, before any picture or example. There is no method figure.
3. Most results are in run-on bullet paragraphs with 10+ numbers each (Sec. 5 "Controls", Sec. 3 "Robustness"). The ladder arm names (lin, rlin, plin, linxh, clin, slin, iso, isot, mslin, hslin) are introduced in one paragraph (Setup, "Add-on readouts") and used 3 pages later.
4. Wording problems against claim register v2 (see Sec. 6): the abstract says "at every layer we test" (the register says late layers G3 L22 / G2 L24 show no rise within p<=2); the abstract says "no standard fidelity metric locates the loss" (the register wording is "not demonstrated", underpowered, 6-13 effective layers); "regression-dilution account ... predicts" needs "qualified" language (a compressive nonlinearity gives the same curve); isot overshoots on Gemma 2 (+0.11), and "does as well as" hides that.
5. Hard-coded TODOs (red) sit in the abstract-adjacent Table 1 and in Setup/Fig. 1/Theory/Discussion/Conclusion. Reviewers will see them. P68/P69 is not done, so remove the locator from the headline entirely (see the outline below).

## 1. One-sentence contribution, and does page 1 deliver it?

Proposed one-sentence contribution:
> Sparse-autoencoder reconstructions shrink small causal steps along a task subspace by an amount that depends on step size and depth, standard fidelity metrics do not locate the loss, and the lost signal is recoverable from the encoder input by a nearly isotropic re-insertion but not from the sparse code.

Does page 1 deliver it? Partly.
- The first two abstract sentences set up the question well ("how much of a causal task variable survives").
- The headline (steps are shrunk, size-dependently) appears only in sentence 4 and is never stated as a plain claim. The title is the claim, but the abstract never says "SAEs shrink small steps".
- "Capture" is defined inside a 50-word sentence with rank-8 DAS, two models and "Gemma Scope JumpReLU dictionaries". The reader has no intuition for what a number like 0.37 means (it means 63% of the causal effect is lost).
- The intro's "What we find" list is good, but it comes after an equation-free but symbol-heavy definition paragraph, and "gap" is defined as "the behaviour lost" and then never used again (see Sec. 4).
- The intro has no motivation sentence about why anyone cares (circuit analyses run the model on x-hat), no contribution statement in plain words, and no figure.
- Nothing on page 1 tells the reader what the practical takeaway is.

Fix: use the replacement abstract and intro in Sec. 3 below. Put the one-sentence contribution as the first sentence of "What we find".

## 2. Proposed outline for 8 pages of main text (ICML limit is 8 pages excluding references/appendix; the draft fills about 4.5)

Budget (two-column, pages):
| Sec | Content | Pages |
|---|---|---|
| 1 Intro | motivation, Fig. 1 (method/schematic, new), contributions, scope/non-claims (3 lines) | 1.25 |
| 2 Setup and definitions | models/dictionaries; task variable, subspace U; true vs features-only write-back, with equations; capture and flip capture; Table 2 setup (new); readout "ladder" in a compact table (move details to App.) | 1.25 |
| 3 Atlas | Fig. 2 atlas (G2, G3, three tasks); behaviour numbers; fidelity-does-not-locate; short "where the loss sits" | 1.25 |
| 4 Step size | Fig. 3, Table 3, caveat on range; reading | 1.0 |
| 5 What restores capture | Table 4 ladder contrasts (replace the number-dense paragraph); Fig. 4 arms; three takeaways: needs x not the codes, isotropic, not band specific | 1.5 |
| 6 Account | Proposition-style statement (1 small theorem-like box with equations), what it predicts, what it does not explain; toy reproduces | 0.75 |
| 7 Discussion, related work, limitations, conclusion | merged; related work short | 1.0 |
Total about 8.0. Impact statement and refs are outside the limit.

What to ADD (to fill from 4.5 to 8):
1. **Fig. 1 (method schematic)**, top of p.1 or p.2: a three-panel diagram of the pair (A,B), x_A - x_B projected on U, and the two write-backs. Left: true write-back (x_B + P_U(x_A - x_B)). Middle: features-only write-back (x_B + P_U(x-hat_A - x-hat_B), B's error kept). Right: capture = ratio of answer logit-diff shifts. Use one concrete example prompt (people-cities).
2. **Equations** for true write-back, features-only write-back, capture, flip capture, step size p, along-U gain gamma_U. Ready-to-paste LaTeX in Sec. 5 below.
3. **Setup table (Table 2)**: models, SAE family, L0, layers, tasks, #pairs, DAS rank/seeds, #cells. Ready-to-paste in Sec. 5.
4. **Table of ladder arms** (name, input to ridge, what it tests) replacing the one-paragraph glossary. Ready-to-paste below.
5. **A one-paragraph worked example** of reading the atlas, e.g. "PC at Gemma 3 L15: true write-back flips N pairs, features-only flips 2%". Put one example prompt in Fig. 1.
6. **A results narrative** (3-4 sentences) at the start of each section that says what question the section answers, the answer, and the transition to the next ("Capture is low; is the loss a fixed factor? No (Sec. 4); what restores it? (Sec. 5)").
7. A **Table 4** (ladder contrasts) in the main text instead of the paragraph; the numbers are already in the draft.
8. Move **Fig. 3 arms bar chart** to full text-width if space allows; add the identity annotation ("capture = base + alpha").

What to MOVE to appendix (the draft keeps too much in the main text in some places and too little structure in others):
- Table 1 (claims/evidence/status, full-width, p.2): shrink to 5 rows and fold into the Intro as a "scope" box, or move to App. Hypothesis ledger (already exists as Table in App. I). It currently pushes everything on p.2 and contains a red TODO row.
- Robustness items (i)-(v) in Sec. 3: keep (ii) and (iii) in one sentence each; move the rest (rank-1 DAS, placebo pairs, refusal direction) to App.
- The 17-number arms paragraph in Sec. 5: keep in Fig. 4 + Table 4; per-arm means for both models go to App. (they are already in docs and App. "Controls box").
- "Dictionary-level scale statistics" paragraph (5 dictionaries, P68/P69 pending): move to App. or drop until P68/P69 lands.
- Negative results (Sec. 7) can be a 4-line paragraph at the end of Sec. 5, details in App.
- Full list of ladder arms (iso, isot, linr_k, hslin, h2slin): table in App.; main text names only lin, rlin, plin, clin, linxh, isot and "band controls".
- The "what the theory does not explain" paragraph stays in the main text (it is a strength), but the Gaussian toy and Stein derivation details go to App. (they exist).

What to CUT or DEFER:
- The label-free locator (alpha_isot, P68/P69). It is "qualified" in the register and untested; keep a single sentence in Discussion ("a candidate locator, untested") and remove every TODO. If P68/P69 lands, add as a short Sec. 6.
- "Why not a better score" in Discussion: speculative and tied to the locator.

## 3. Replacement abstract and introduction (claims checked against register v2)

Notes on consistency: no "pure attenuation" (the register allows it only for Gemma 2 under C3; do not use it), no "sub-threshold carrier" or dead-zone attribution, fidelity metrics wording "not demonstrated", step-size range stated as p<=2, post hoc. Numbers all come from register/main.tex.

### Abstract (about 190 words, ready to paste)
```latex
\begin{abstract}
Circuit analyses increasingly run a language model on a sparse autoencoder's (SAE) reconstruction $\hat x$ of the residual stream $x$, and standard checks such as variance explained say little about whether the variable a model uses for a task survives.
We measure this directly.
For each task we find a rank-8 causal subspace $U$ of the residual stream and define \emph{capture} as the answer-logit effect of writing back only the SAE's reconstruction of $U$ divided by the effect of the true write-back (capture $=1$ means nothing is lost).
Across layers of Gemma~2~2B and Gemma~3~1B with Gemma Scope dictionaries, capture is well below 1 and depends on depth and model: on Gemma~3 it falls from $\ge0.9$ in early layers to $0.37$--$0.49$ at layer~15, where the reconstruction flips only 2\% and 13\% as many answers as the true write-back (people--cities, object tracking).
The loss depends on the \emph{size} of the step: averaged over the layers we test, doubling the natural step restores about 86--90\% of the logit effect and essentially all flips, while a quarter step is recovered only about 53--63\%; a constant shrinkage factor would give a flat curve.
Label-free fidelity statistics did not add predictive value for capture beyond a smooth depth trend, but this test is underpowered (6--13 effective layers), so we call it not demonstrated.
A ridge regression from the encoder's input $x$ to the reconstruction error, fitted on generic text without labels, raises capture by $+0.29$, whereas the same regression on the active codes or on $\hat x$ lowers it.
The repair is nearly isotropic: one scalar re-insertion of $x$ does as well as the full linear map, and ridges on any band of the encoder pre-activations recover most of it, so we do not attribute the loss to the JumpReLU dead zone.
A regression-dilution account of thresholded codes explains the shape of the step-size curve and a rank law for the repair, though a compressive nonlinearity would give a similar curve; we list what it does not explain.
\end{abstract}
```
(Note: "$+0.29$" is the lin contrast, 54 cells. Model and dictionary are confounded; this is stated in the intro and limitations, add one clause to the abstract if space: "model, dictionary recipe and sparsity are confounded".)

### Introduction (ready to paste; replaces Introduction through "What we do not claim"; keep Table 1 only in shortened form or move it to App.)
```latex
\section{Introduction}
Sparse autoencoders (SAEs) decompose a language model's activations into sparse, often interpretable features, and circuit analyses increasingly run the model on the SAE reconstruction $\hat x$ in place of the residual stream $x$ \citep{bricken2023monosemanticity,cunningham2023sparse,marks2025sparse}.
Such analyses assume that the reconstruction keeps the information the model uses for a task.
The standard checks, variance explained and loss recovered, average over all directions and tokens and say little about whether this holds for the \emph{small, task-specific differences} that circuits act on.
We ask the question causally: if we copy the part of a minimal-pair difference that lies in a task subspace, how much of the behavioural effect survives when the copy goes through the SAE?

\paragraph{Setup in one paragraph.}
For a minimal pair $(A,B)$ that differs in a task variable (for example two people living in different cities), we find a rank-8 subspace $U$ by distributed alignment search \citep{geiger2023das}.
The \emph{true write-back} patches $P_U(x_A-x_B)$ into $B$'s forward pass; the \emph{features-only write-back} patches the SAE's version $P_U(\hat x_A-\hat x_B)$ and keeps $B$'s own SAE error.
\emph{Capture} is the ratio of the mean answer-logit-difference shifts they cause (\cref{fig:method}; definitions in \cref{sec:setup}), so capture $=1$ means the SAE loses nothing along $U$.

\paragraph{What we find.}
SAE reconstructions \emph{shrink small causal steps}: the shrinkage depends on the step size and on depth, standard fidelity scores do not locate it, and the lost signal is recoverable from the encoder's input but not from the sparse code.
\begin{enumerate}\setlength\itemsep{0pt}
\item \textbf{Capture is far from 1 and depends on depth and model} (\cref{sec:atlas}). On Gemma~3 it falls from $\ge0.9$ to $0.37$--$0.49$ at layer~15, where only 2\% (people--cities) and 13\% (object tracking) as many answers flip as under the true write-back. Label-free fidelity statistics did not add predictive value over a smooth depth trend (not demonstrated; the test is underpowered).
\item \textbf{The loss depends on step size} (\cref{sec:step}). Doubling the natural step restores about 86--90\% of the logit effect and essentially all flips; a quarter step is recovered about 53--63\%. A constant shrinkage factor predicts a flat curve.
\item \textbf{What restores it} (\cref{sec:ladder}). A label-free ridge from $x$ to the SAE error raises capture by $+0.29$; the same ridge on the active codes or on $\hat x$ lowers it. The repair is nearly isotropic: a single scalar re-insertion of $x$ matches the full linear map, and no band of the encoder pre-activations is special, so we do not attribute the loss to the JumpReLU dead zone.
\item \textbf{A regression-dilution account} of thresholded codes (\cref{sec:theory}) explains the shape of the step curve and a rank law for the repair; a compressive readout would give a similar curve, so it does not isolate the mechanism.
\end{enumerate}
We also report negative results: scalar, per-axis and matrix gains on the codes, label-free low-rank subspaces, KL fine-tuning and a difference-aware loss do not repair capture (\cref{sec:neg}).

\paragraph{Scope.}
A ridge on $x$ re-inserts part of $x$ by construction, so ``the information is in $x$'' is not the finding; the finding is which readouts restore capture. We study two dictionary families (Gemma Scope and Gemma Scope~2), so model, dictionary recipe and sparsity (mean $L_0\approx80$ vs $\approx22$) are confounded, and we describe two model$\times$dictionary combinations rather than a property of ``Gemma~3''. We do not claim that fidelity metrics cannot work, that the repair is a useful interpretability tool, or that the JumpReLU dead zone is the cause.
```
Also needed: `\label{fig:method}` Fig. 1, see Sec. 5.

## 4. Jargon and undefined terms, and where to define them

| term | problem | fix (where) |
|---|---|---|
| **capture** | defined in the abstract with no intuition; "can exceed 1" appears only in Setup | one-sentence plain definition in the abstract and intro (1 = nothing lost, 0 = nothing recovered); equation in Sec. 2; say what >1 means (overshoot) |
| **flip capture** | first used in the abstract as "flips only 2%/13%"; defined in Setup | define in intro Setup paragraph: "share of pairs whose top-1 answer becomes A's, relative to the true write-back" |
| **gap** | defined in the intro ("behaviour lost when only x-hat is copied") and then not used; "deficit" is used later for the same thing | delete "gap"; use "deficit = 1 - capture" once in Sec. 2 and keep only that |
| **true write-back / features-only write-back** | needed before the abstract numbers make sense | Fig. 1 plus equations in Sec. 2 |
| **write-back** | non-standard; reader may not know it is an activation patch | "activation patch (write-back)" at first use |
| **NLDR** | not defined in the main text; check the grep, it appears in App. only if at all | spell out at first use or drop (a search of main.tex finds no definition) |
| **DAS (distributed alignment search)** | cited, not explained | one sentence in Sec. 2: "a learned rank-8 subspace whose swap reproduces the task effect (KL objective, 3 seeds)" |
| **rank-8 / mediated share** | "mediates 0.5--0.7 of the clean A/B effect" needs one sentence on what mediates means | Sec. 2 |
| **JumpReLU, threshold theta, dead zone, sub-threshold band** | "dead zone" and "sub-threshold" are used without a definition (z, theta not introduced until Sec. 6) | Define z (encoder pre-activation), theta (learned per-latent threshold), f = z 1[z>theta], dead zone = latents with 0<z<=theta, in Sec. 2 (Models and dictionaries) |
| **lin, rlin, plin, linxh, clin, slin, linr_k, iso, isot, mslin, hslin/h2slin, near/far** | arm names appear in a code font with no motivation, 5 pages before they are used; "hslin/h2slin" is not even defined in the main text | Table 4 (ladder) in Sec. 5 below: name, ridge input, what it tests. Use the names only after the table. In the abstract and intro, use plain words ("ridge on x", "ridge on the codes") |
| **ladder** | metaphor; "information ladder" in the appendix | call it "readout comparison" or define at first use ("a ladder of readouts of increasing access to x") |
| **lin = ridge ... to the error epsilon = x - x-hat** | "Identity" paragraph's L(x) notation is dense | explain in 2 sentences with equation (see Sec. 5) |
| **isot, alpha = tr(W_lin)/d** | "isotropic re-insertion" never explained | one sentence: re-insert a fixed fraction alpha of the centred input, x-hat + alpha (x - m), equal in all directions |
| **gamma_U, cos_U, s\*** | symbols appear in "Where the loss sits" without definitions | define: gamma_U = along-U gain (ratio of lengths), cos_U = along-U cosine, s\* = 1/capture |
| **FVU, CE increase** | standard but not expanded | expand at first use (fraction of variance unexplained, cross-entropy increase when splicing) |
| **effective layers** | 6--13 "effective layers" has no definition | "number of independent layers after removing the smooth depth trend (block-out validation)"; ask the authors what is meant and state it |
| **layer-cluster interval** | used in 10 places | footnote: bootstrap over layers (clusters) of mean contrast |
| **Pile 10k, generic text, label-free** | used as "no labels" | one sentence in Sec. 2: "fitted on 10k generic Pile tokens, no task labels or pairs" |
| **PC / OT / IOI** | abbreviations used before explained in the atlas caption | spell out in Table 2 and Fig. 2 caption |
| **Prop. 2 / Proposition** | "agrees with Prop.~2" but the main text has no numbered propositions | either state the propositions or write "(2) of Sec. 6" |
| **pre-registered box, C1, C2a, C2b, p<=2, post hoc** | internal lab vocabulary ("box", "batch", "P68/P69") | say "pre-registered controls"; rename C1/C2a/C2b as "scalar test", "band test" with a footnote; never use P-numbers in main text |
| **"Capture can exceed 1"** | not explained | "overshoot, e.g. when the repair adds more than the lost signal" |

## 5. Ready-to-paste LaTeX

### 5.1 Method figure (Fig. 1), TikZ skeleton (add `\usepackage{tikz}`; replace with a drawn figure if preferred)
```latex
\begin{figure*}[t]\centering
\begin{tikzpicture}[font=\small, box/.style={draw,rounded corners,align=center,inner sep=4pt}, >=stealth]
  \node[box] (A) at (0,1.2) {prompt $A$\\ ``Alice lives in\ldots''};
  \node[box] (B) at (0,-0.6) {prompt $B$\\ (differs in task variable)};
  \node[box] (D) at (4.0,1.2) {$x_A-x_B$,\\ project on $U$};
  \node[box] (T) at (8.2,1.6) {true write-back\\ $x_B+P_U(x_A-x_B)$};
  \node[box] (F) at (8.2,-0.2) {features-only\\ $x_B+P_U(\hat x_A-\hat x_B)$\\ (B's SAE error kept)};
  \node[box] (C) at (12.4,0.7) {capture $=\dfrac{\Delta D_{\text{feat}}}{\Delta D_{\text{true}}}$};
  \draw[->] (A)--(D); \draw[->] (B)--(D);
  \draw[->] (D)--(T); \draw[->] (D)--(F);
  \draw[->] (T)--(C); \draw[->] (F)--(C);
\end{tikzpicture}
\caption{Capture. We patch the task-subspace component of a minimal-pair difference into run $B$, once from the true residual stream and once from SAE reconstructions, and compare the change in the answer logit difference $D$. Capture $<1$ means the SAE shrinks the step along $U$.}\label{fig:method}
\end{figure*}
```

### 5.2 Definitions (Sec. 2, replaces the "Capture" paragraph)
```latex
\paragraph{Write-backs and capture.}
Let $x_A,x_B\in\R^d$ be residual-stream vectors at the answer position for the two prompts of a minimal pair, $\hat x=\mathrm{SAE}(x)$, and $P_U$ the orthogonal projector onto the rank-8 task subspace $U$.
The \emph{true write-back} replaces $x_B$ by $x_B+P_U(x_A-x_B)$; the \emph{features-only write-back} replaces it by $x_B+P_U(\hat x_A-\hat x_B)$ (the SAE error of $B$ is kept).
With $D=\ell_A-\ell_B$ the answer logit difference,
\begin{equation}
\mathrm{cap}=\frac{\mathbb E\big[D(\text{features-only})-D(\text{clean }B)\big]}{\mathbb E\big[D(\text{true write-back})-D(\text{clean }B)\big]},
\end{equation}
averaged over three DAS seeds. $\mathrm{cap}=1$ means no loss; $\mathrm{cap}>1$ is overshoot; the \emph{deficit} is $1-\mathrm{cap}$. \emph{Flip capture} is the share of pairs whose top-1 becomes $A$'s answer under the features-only write-back, relative to the true one.
\paragraph{Step size.} For $p>0$ we replace $x_A-x_B$ by $p\,(x_A-x_B)$ (the \emph{natural step} is $p=1$) and divide by the true write-back at the same $p$, so the model's own nonlinearity cancels.
\paragraph{Thresholded codes.} A JumpReLU SAE encodes $z=W_ex+b$, keeps $f_i=z_i\mathbb 1[z_i>\theta_i]$ and decodes $\hat x=Df+b_d$; the \emph{dead zone} is $0<z_i\le\theta_i$, where a latent is positive but silent.
```

### 5.3 Setup table (Table 2)
```latex
\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Experimental setup.}\label{tab:setup}
\begin{tabular}{lll}\toprule
 & Gemma 2 2B & Gemma 3 1B\\\midrule
SAE family & Gemma Scope, 16k JumpReLU & Gemma Scope 2, JumpReLU\\
Mean $L_0$ & $\approx80$ & $\approx22$ (and denser variant)\\
Layers & 2--24 & all 26\\
Tasks & PC, OT, IOI, add-chain & PC, OT, IOI\\
Pairs per cell & 150 (OT 450) & 150 (OT 450)\\
Subspace & rank-8 DAS, KL objective, 3 seeds & same\\
Cells (atlas) & \multicolumn{2}{c}{252, 0 removed by the behavioural gate}\\\bottomrule
\end{tabular}\end{table}
```
(PC = people--cities, OT = object tracking, IOI = indirect-object identification. Verify the cell counts per model against Table A1.)

### 5.4 Readout table (Table 4, replaces the "Add-on readouts" paragraph and the arm names)
```latex
\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Add-on readouts. All maps are fitted on 10k generic Pile tokens without labels and add a correction to $\hat x$.}\label{tab:ladder}
\begin{tabular}{lp{5.4cm}}\toprule
name & what it is\\\midrule
\texttt{lin} & ridge from $x$ to the error $\varepsilon=x-\hat x$\\
\texttt{rlin}, \texttt{plin} & controls: random map of equal norm; \texttt{lin}'s map applied to a different row's difference\\
\texttt{clin}, \texttt{linxh} & same ridge but from the active codes or from $\hat x$\\
\texttt{isot} & scalar: $\hat x+\alpha(x-m)$, $\alpha=\mathrm{tr}(W_{\texttt{lin}})/d$; \texttt{iso} uses a scalar ridge\\
\texttt{slin}, \texttt{mslin}, near/far, random half & ridge from a band of the pre-activations: sub-threshold, mirror ($-\theta\le z<0$), near or far half of the sub-threshold band, random half of the latents\\
\texttt{linr}$k$ & rank-$k$ truncation of \texttt{lin}\\\bottomrule
\end{tabular}\end{table}
```

### 5.5 Section 5 results rewritten as a narrative (replaces "Contrasts" and "Controls" paragraphs' first sentences; keep the numbers)
```latex
\paragraph{Reading the ladder.}
We ask which readouts restore capture. Three results (Table~\ref{tab:contrasts}, Fig.~\ref{fig:arms}):
(i) \emph{the repair needs $x$.} A ridge from $x$ raises capture by $+0.29$, a random map or another row's map does nothing, and ridges from the codes or $\hat x$ lower it;
(ii) \emph{the repair is isotropic.} A single scalar $\alpha\approx0.41$ recovers at least as much as the full linear map (Gemma~3 $.963$ vs $.935$; Gemma~2 $1.107$ vs $1.061$, an overshoot);
(iii) \emph{no band is special.} Sub-threshold, mirror, near, far and random halves of the pre-activations all recover most of the loss, so specificity to the dead zone is not established.
```
and a Table 5 (`\label{tab:contrasts}`) with rows: lin +0.29 [0.25,0.33], rlin 0.000 [-0.003,0.003], plin +0.005, clin -0.068 [-0.091,-0.043], linxh -0.053 [-0.073,-0.032] (change in capture, 54 cells, layer-cluster intervals).

### 5.6 Tightened Sec. 3 heading and lead-ins (examples)
- "Capture depends on depth and model, and is not predicted by fidelity" ->
  "\section{How much is lost? A depth atlas}" and add the opening sentence: "We compute capture for every layer, task and model; the main pattern is a mid-depth dip on Gemma~3 and a gradual decline on Gemma~2 (Fig.~\ref{fig:atlas})."
- Sec. 5 heading: "What restores capture: the ladder" -> "What restores capture?"
- Sec. 4: add first sentence "Is the loss a constant fraction of the step? No."

## 6. Places that are hard to follow, and fixes

Numbers refer to main.tex sections.

Abstract
1. Sentence 3 packs 4 definitions. Split (see replacement).
2. "doubling the natural step restores ... all flips at every layer we test": conflicts with register (G3 L22 and G2 L24 show no rise within p<=2; Table 3 is a mean over 6 and 4 layers). Replace with "averaged over the layers we test". Also "flips" needs its definition.
3. "no standard fidelity metric locates the loss": too strong; the register says not demonstrated. Fixed in the replacement.
4. "a label-free ridge on x raises capture by +0.29, whereas the same ridge on ... lowers it, and a random map or another row's map does nothing": three contrasts in one sentence; fine in the new text.
5. "(rank-k repair ~ (k/d)^p)": dense; reduced to "rank law" in the replacement; define in Sec. 5.
6. "the far half of the sub-threshold band": unexplained jargon; replaced by "any band of the encoder pre-activations".

Intro
7. The "Capture" paragraph uses P_U, x-hat, KL and "gap" before the reader has an example. Replaced with a one-example paragraph and Fig. 1.
8. "What we do not claim" ends with "Sec. ~\ref{sec:ladder}" twice and says "Gemma Scope 2" with no explanation; fixed in the replacement (scope paragraph).
9. Table 1 appears on p.2 full-width, before the reader has seen the experiments, and has a red TODO. Move to App. or shrink, drop the P68/P69 row. The "dropped" row ("Dead zone is the carrier | failed C2a/C2b") uses internal names.

Sec. 2 Setup
10. All the setup is a block of 5 bold run-in paragraphs; 'Add-on readouts' is 12 names in one paragraph. Use Table 2 and Table 4.
11. "A behavioural filter (no-effect gate) removes 0 of 252 atlas cells and is depth-invariant": say what the gate requires.
12. "we print this mediated share beside captures in the appendix [TODO]": either do it or delete the clause; a reviewer will see the TODO.
13. "Different seeds find different subspaces (cosine 0.26--0.6) but capture varies by 0.005--0.018, so capture is a property of (layer, dictionary, step size)": the logic is a leap; add "a property of the SAE and the step, not of one rotation".
14. "Capture can exceed 1." is dropped in; say why.

Sec. 3 Atlas
15. "dip contrast 0.27 [0.09, 0.37] (task-cluster interval)": say what is contrasted ("mean capture at layers 13-17 minus layers 9-11"; confirm in the appendix).
16. "Fidelity does not locate the loss" paragraph: 7 statistics in a parenthesis and then one sentence of conclusion. Say first: "None of these is a useful predictor". Then the list. Keep "not demonstrated; with 6--13 effective layers the test is underpowered".
17. "Where the loss sits: the answer token" paragraph is 8 sentences mixing Gemma 2 stats (cos_U, length ratio, gamma_U) and Gemma 3 last-row stats. Split into two short paragraphs: what the SAE keeps (aligned but short), and where it is lost (the last token). Define gamma_U, cos_U, s\*.
18. The word "mediates" and "mediated share" (0.5--0.7) appear without a definition.
19. "Robustness" (i)-(v) is one paragraph of five items with 10 numbers; compress to a bullet list or move most to App. (item (iii) replicate floor 0.031 is important: keep it).
20. Fig. 2 caption: "(sparser dictionary)", "isolated drops at layers 13 and 17 with the sparser dictionary only": explain which dictionaries are drawn; has a TODO in the caption; remove.

Sec. 4 Step size
21. "we pass the residual x_B+p(x_A-x_B) through the SAE, write back its component along U, and divide by the true write-back at the same p": clear after the new definition in Sec. 2. Add a sentence on why p matters ("small steps are what circuits use; a quarter step ~ weak concept shift").
22. The sentence "The rise from p=1/4 to 2 is +0.33 ... and is the same at the dip layers (0.39) and at layers 9--11 (0.39)": numbers repeated from the table; split into "size of effect" and "same at dip and non-dip layers".
23. The caveat paragraph has the history of pre-registration; it is important for honesty but long. Cut to three sentences: range restricted to p<=2 because the model's own response is not monotone beyond; this restriction is post hoc; the result does not isolate the dead zone. Move the pre-registration pass/fail detail to App.
24. Table 3 has no caption subtitle explaining the 6 and 4 layers (which?). Name them in the caption.

Sec. 5 Ladder
25. "Identity" paragraph is the hardest passage in the paper ("With the ridge penalty -> 0, lin rebuilds the reconstruction as x+[x-hat - L(x)]"). Give the idea first: "Because lin adds a prediction of the error from x, part of the result is x itself; therefore the number that matters is the difference between readouts". Put the equation after.
26. "Contrasts" paragraph: five numbers and five arm names in one sentence; replace with Table 5.
27. "The repair is also pair-specific: its correlation with the true write-back rises in 15/15 cells, which no common gain can do." Cryptic. Say "the repaired write-back correlates better with the true one per pair, so it is not just a gain".
28. The "Controls" paragraph lists 18 mean-capture numbers; replace with Fig. 4 + one sentence (see 5.5) and put numbers in App.
29. "Isotropic account" bullet: "capture is exactly cap_base + alpha" is the key insight and is buried. Make it a displayed equation and a one-line explanation: "a scalar re-insertion of x adds alpha times the true write-back along U, so capture rises by alpha". Then state that C1 only compares lin with a weak scalar, and the label-free scalar isot (alpha~0.41) is at least as good. State that isot overshoots on Gemma 2.
30. "No band specificity" bullet states two failed pre-registered rules with numeric ratios; reword for a general reader and keep the density-mismatch caveat ("the far half holds ~7x more entries").
31. "Rank law" bullet: introduce k and d; say what the law means ("repair grows roughly polynomially with the number of directions the ridge spans").
32. Final sentence ("Across 58 cells Delta_lin = 0.77 ... ") is unmotivated; either explain or move to App.

Sec. 6 Account
33. The section is the least readable: "Stein's lemma", "R^2_U", "winner's-curse slope", "jump law Phi(u)+tau phi(u)" in 3 bold sentences. Present as: Setup (one sentence), Claims 1--3 as an enumerated list with one sentence of intuition each ("codes that are only sometimes on respond to small shifts only through the chance that they switch on, so a small step is under-passed"), then "What it does not explain". Move derivation to App. (exists).
34. "Prop. 2" is referred to, but no Prop. exists in the main text. Reference the appendix proposition or state them.
35. "Dictionary-level scale statistics" ("sparser dictionary hides ~65x ...") has numbers for 5 dictionaries with unspecified meaning ("hides as many positive pre-activations as it keeps": ratio of latents with 0<z<=theta to L0). Define the ratio or move to App.; it has a TODO.

Sec. 7-8
36. "Negative results" at 4 lines is too dense and detached; fold into Sec. 5 as a final paragraph, or expand to a small table (what was tried, result).
37. Discussion: "up to half at mid-depth" ok; "will under-estimate effects of small shifts and over-state the relative importance of the error term" is a prediction not tested: soften to "may". The "(2) a scalar re-insertion ... we do not recommend it" is fine.
38. "Why not a better score" paragraph rests on the untested locator; delete or turn into one sentence of future work.

Related work / Limitations / Conclusion
39. Related work is fine in content but has a TODO and no sentence saying how this paper differs from Engels et al. ("dark matter"): add "they study the error as a function of x and CE; we study the loss of a causal variable and its step-size dependence".
40. Limitations: item (v) is hard to parse ("~438 add-on cells ... Bonferroni over four"). Rephrase: "All add-on contrasts except four declared in advance are post hoc".
41. Conclusion contains a TODO and the locator; rewrite: "Replacing x by x-hat loses a size-dependent share of a task's causal variable, invisible to ... deepest at mid-depth on Gemma 3 ... recoverable from the encoder's input by nearly isotropic re-insertion but not from the sparse code. Open: whether any label-free statistic predicts where, and whether other dictionary families behave similarly."

Global
42. Pervasive TODOs (red) in main text: Table 1 row, Setup (mediated share), Fig. 2 caption, Sec. 6 (P68/P69), Discussion, Related work, Conclusion. Resolve all before submission; if P68/P69 does not land, remove the locator everywhere.
43. Numbers: write one decimal convention (0.37 vs .37 vs .53 in tables); keep "0.xx" in text, ".xx" only in tables.
44. Internal vocabulary to purge from the main text: "box", "batch", "pre-registered box", "P68/P69", "cells" without a definition (define a cell = layer x task x dictionary).
45. Figures: Fig. 3 and Fig. 4 captions state the conclusion but not what the axes/markers are; add "x: ..., y: ...". Check readability at column width (view PDF p.3-5 once rebuilt).
46. "Gemma Scope 2": say in Sec. 2 that it is a separate release with different training (Matryoshka, skip transcoders), as the cause of the confound.

## 7. Compliance checklist against claim register v2
- No "pure attenuation" in the replacement text. (Register allows it only for Gemma 2 in C3; do not use as a headline.)
- No "sub-threshold carrier" or dead-zone attribution; dead-zone claim stays "untested hypothesis".
- Fidelity: "not demonstrated" kept (abstract, intro).
- alpha_isot as locator: not claimed (qualified; P68/P69 pending).
- Step-size: stated for p<=2 and described as post hoc in Sec. 4; abstract says "averaged over the layers we test".
- isot overshoot on Gemma 2 stated; model/dictionary confound stated in the scope paragraph.
- Threshold account: "qualified" wording (compressive nonlinearity gives the same curve) kept in the abstract and intro.
