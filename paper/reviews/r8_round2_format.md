# R8: copy edit and ICML format check, round 2

Basis: main.tex (170 lines), appendix.tex, tables/*.tex, main.pdf (29 pp., built 13:20), main.log. Pages 1-8 and 15-29 rendered at 80-130 dpi and read. No paper files were edited.

## 0. Verdict

The draft is close to submittable on format. Main text, including Conclusion and Impact Statement, ends mid-page 6; the references run p.6-7 and the appendix starts p.8. The budget is therefore about **1.6 pages free** under the 8-page limit. All figures are now full-width and mostly legible. Three visible layout defects remain on pages 1-5, plus several internal-vocabulary leaks (mostly in the appendix and table captions) and a handful of undefined symbols. The reviewers' scores will move most if the free space goes to a visual of the theory (toy versus real step curve) and a forest plot of the ladder contrasts (Sec. 6 below).

## 1. Status of the earlier fix lists

### r3_writing.md
| item | status |
|---|---|
| Replace abstract/intro, plain-words capture definition | applied (abstract is still too long, see Sec. 3) |
| Fig. 1 method schematic | applied, but the label collides with a box (P1) |
| Equations for write-backs and capture | applied (eq. 1) |
| Readout table replacing the arm glossary | applied as Table 1, **but it overflows the column** (P1) |
| Delete "gap", NLDR | applied |
| TODOs removed | applied (no red text in the PDF) |
| Remove P68/P69 from headline | applied in main text; still present in the appendix index (P2) |
| "every layer"/"no metric locates" wording | applied ("did not demonstrate") |
| Define P_U, gamma_U, cos_U, s*, FVU, CE, "layer-cluster" | partly: gamma_U, cos_U, s* defined; **P_U, FVU, CE, layer-cluster, Phi/varphi, D clash remain** (P4) |
| Move Table 1 ledger to appendix | applied |
| "box", "C1/C2a", Prop. numbering in main text | **not fixed** ("pre-registered box", "C1", "this box") (P3) |
| Section opening sentences (question, answer, transition) | not applied; Sec. 3 and 5 still open with dense numbers |
| Move robustness items and arms paragraph to appendix | partly: the 17-number arms paragraph is still in main text (Sec. 5 "Controls") |

### r5_format.md
| item | status |
|---|---|
| Figures to figure* | applied (Fig. 2 atlas, 3 step, 4 arms are 0.92-1.0 of text width) |
| Fig. 3 (arms) tick labels overlap | **not fixed** (still collide at p.5) |
| Atlas caption "0.37-0.49" mismatch | fixed (0.37-0.39 sparse, 0.49-0.61 dense) |
| Atlas caption "Gemma 2 declines to 0.58-0.75" | **not fixed**; the plot shows end values from 0.58 to about 0.85 (add-chain and IOI-like lines) |
| Step caption "at every layer" | softened, but still "at all layers except the last", while several grey lines in the plot are flat or fall |
| Arms caption "every band recovers most" | partly fixed ("less on Gemma 2"); the near half recovers 47% (G3), 31% (G2) per Table 3 |
| Table 2 overflow (45 pt) | **not fixed** (log line 958 is the step table or Table 3 area; see P1) |
| Appendix placebo table overfull (105 pt) | fixed; only 0.96 pt boxes in the ledger remain |
| Raw identifiers in appendix columns | **not fixed** (g_whole, s_star, das8, entity_track, ioi_control, feat_A_tit_s) |
| Layer printed as 12.000 | fixed (appendix tables now print integers) |
| Unreferenced tables | fixed: every table label is cited (appendix sections cite them in lists). Unreferenced: Fig. 1 (`fig:method`), `sec:setup`, and the `app:*` section labels |
| Reference-list defects (BIB_TODO) | partly: two URL lines overflow by 392 pt and 102 pt; several entries have no venue (Gao, Rajamanoharan 2024a, Bussmann BatchTopK, Paulo, Gemma Team) |
| Hand-typed "Fig./Sec." versus cleveref | consistent now (cleveref everywhere in main text); appendix still mixes "Tab.~\ref" and "Sec.~\ref" |

## 2. Prioritized fixes

### P1. Visible layout defects on pp. 1-5 (fix first)

**(a) Table 1 (readouts) is cut off at the right edge.** The `ll` tabular is 85 pt wider than the column (log line 942). The long row text for rlin/plin is clipped on p.2. Replace the tabular:
```latex
\begin{tabular}{@{}l p{5.7cm}@{}}\toprule
name & ridge input $\to$ error $\varepsilon=x-\hat x$\\\midrule
\texttt{lin} & $x$ \\
\texttt{rlin}, \texttt{plin} & random map of equal norm; \lin's map applied to another row (37 positions earlier)\\
\texttt{linxh}, \texttt{clin} & $\hat x$; active codes $f$\\
\texttt{slin} & positive sub-threshold part $z\mathbb 1[0<z\le\theta]$\\
\texttt{isot}, \texttt{iso} & scalar: $\hat x+\alpha(x-m)$ with $\alpha=\mathrm{tr}(W_{\lin})/d$; scalar ridge\\
mirror & $z\mathbb 1[-\theta\le z<0]$ (not in the dead zone)\\
near, far & halves of the dead zone: $z>\theta/2$; $z\le\theta/2$\\
random half & a random half of the latents (and its complement)\\\bottomrule
\end{tabular}
```
Also define $m$ (mean of $x$ on generic text) in the caption: "... $m$ is the generic-text mean of $x$."

**(b) The step table (Table 2) is 45 pt overfull** (log line 958 refers to the lines 110-114 tabular). Shorten the header and drop one column:
```latex
\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{2.5pt}
\caption{Mean capture by step size $p$ (layer-cluster 95\% intervals) and flip capture at $p=1\to2$.}\label{tab:step}
\begin{tabular}{@{}lcccc@{}}\toprule
 & $p{=}\tfrac14$ & $p{=}1$ & $p{=}2$ & flips\\\midrule
G3 (6 layers) & .53 [.46,.62] & .63 [.54,.72] & .86 [.81,.90] & .51$\to$1.02\\
G2 (4 layers) & .63 [.58,.69] & .80 [.76,.85] & .90 [.80,.995] & .65$\to$1.03\\\bottomrule
\end{tabular}\end{table}
```
(State "G3 = Gemma 3 1B, G2 = Gemma 2 2B" in the caption or write the full names in a `\multicolumn` row; the table is the only place G2/G3 would be abbreviated in main text, so prefer "Gemma 3"/"Gemma 2" and set `\scriptsize` instead if you want the full names.)

**(c) Fig. 1 label collides with the effect box.** The text "cap = E_feat/E_true" touches the right border of the `E_true` box. Replace the last `\node` of the tikzpicture and tighten gaps:
```latex
\node[anchor=west,align=left,xshift=3mm] at ($(e1.east)!0.5!(e2.east)$) {$\capt=E_{\text{feat}}/E_{\text{true}}$\\[-1pt]{\scriptsize effect = mean change of the}\\[-2pt]{\scriptsize answer-logit difference vs.\ clean $B$}};
```
and change `right=14mm` to `right=11mm` for `da, db, tr, fe` (four places) so the label fits inside the margin. Also, `x_B` has no arrow into the true write-back box although the formula uses it; add `\draw[->] (xb.south) -- ++(0,-4mm) -| (tr.south);` only if it does not cross the features-only box; otherwise leave, the caption explains it.

**(d) Fig. 4 (arms) x tick labels overlap** ("lin (ridge on x)", "isot (one scalar)", "iso (scalar ridge)", "slin (sub-thr.)" collide). Table 1 already defines the long names, so use short one-line labels in `make_paper_figures.py`:
```python
labels = ["dict.", "lin", "isot", "iso", "slin", "mirror", "near", "far", "rand."]
ax.set_xticklabels(labels, rotation=0, fontsize=8)
```
Mention "colors: gray = dictionary alone, blue = maps of x, orange = pre-activation bands" in the caption (not stated now).

**(e) Fig. 2 (atlas) legend lacks the add-chain line.** The Gemma 2 panel has a pink line (add-chain) that is absent from the legend (the legend sits in the Gemma 3 panel and lists three tasks). Add `add-chain (Gemma 2 only)` to the legend or put a legend in the second panel. Change the caption's "Gemma~2 declines gradually to 0.58--0.75" to "Gemma~2 declines gradually (0.58--0.85 at the last layer, depending on the task)". The last sentence of the caption should say what the dashed/solid pair is in both panels (it is only printed inside the left panel).

**(f) Step figure caption.** "Capture rises with p at all layers except the last" is contradicted by several flat or falling gray lines on Gemma 3 (two lines drop between p=1 and p=2 at about 0.65). Use: "Capture rises with $p$ in most cells; the last layers (Gemma~3 L22, Gemma~2 L24) are flat because the true response saturates."

**(g) Long URLs in the reference list** (overfull 392 pt: McDougall et al. Gemma Scope 2; 102 pt: Gurnee; 5.8 pt: Wright). Add to the preamble after `\usepackage{hyperref}`:
```latex
\usepackage[hyphens]{url}\Urlmuskip=0mu plus 1mu\relax
\def\UrlBreaks{\do\/\do-\do_\do.\do=\do?\do\&\do\%}
```
and in refs.bib shorten the McDougall URL to the blog landing page or drop `url=` (keep `howpublished`). Also fill the missing venues from BIB_TODO.txt (Gao: arXiv:2406.04093; Rajamanoharan 2024a: arXiv:2404.16014; Bussmann BatchTopK: arXiv:2412.06410; Paulo: arXiv:2501.18823; Gemma Team: arXiv:2503.19786). Verify these ids before use; they are from memory.

### P2. Anonymity and internal vocabulary

No author names, paths, URLs or branch names leak (PDF metadata Author = "Anonymous Authors", no `/home` or username strings in main.pdf or the figure PDFs). Remaining internal vocabulary:

Main text:
- `main.tex:124` "Controls (pre-registered box)" and l.137 "on this box". Replace with "Controls (pre-registered)" and "in this comparison".
- l.133-134 "C1", "(C1: ...)". Replace "C1:" by "scalar test:" and add one sentence in the Isotropy bullet defining it ("lin minus the scalar ridge, required $\ge0.15$"). Also "Pre-registered: slin $\ge2\times$ mirror and near $\ge1.5\times$ far both failed" is fine.
- l.156 "pre-registered controls passed two of four rules" is fine but "rules" is undefined; say "two of four pre-registered criteria".

Appendix (these are the larger leak):
- Section titles: "The information ladder (batches 5--6)", "Oracle scaling and estimators (batch 6)", "Controls box (batch 7)". Rename to "Readout comparison", "Oracle scaling and estimators", "Isotropic and band controls".
- l.2 "P$n$ (pilot/batch number), with PRISM R1--R5 the earlier Gemma 2 study": replace by "Experiments are labelled E$n$ (arbitrary index); E1--E5 are an earlier Gemma 2 study". The name "PRISM" is a project name that is not defined anywhere else in the paper and could identify the repository; avoid it. Same for the index table rows ("PRISM R1--R5", "P0"... "P69"). If renumbering is too costly, a global replace of `P` by `E` in `appendix.tex`, `tables/*.tex` and `make_appendix_tables.py` is mechanical; the minimum is to remove the words "pilot", "batch", "box", "queue" and "PRISM".
- l.28 "P68, P69 ... not yet run (planned)" and l.86 "P68/P69 ... pending": a reviewer should not see a "pending" experiment. Delete both rows and the sentence "Six parts: ... P68/P69"; say "Four parts".
- Table captions: tab_arms ("Controls box (batch 7)"), tab_p62/p63 ("Final-box ladder"), tab_ctrlfid ("box P/6"), tab_ladder/ladder_agg ("batches 5", "(T04)"), tab_training ("batch 4 (P40)"), tab_armcorr ("(batch 7)"), tab_rowgroups ("final box"), hypothesis ledger ("updated after batch 7", "(batch 7)" in H11). Fix in `make_appendix_tables.py`.
- Protocol: `f_pilot`, `das8v2_kl_s0..2`, "frozen result tables of our released code and results" (l.2). Replace by "the pair filter used in all runs", "DAS rank 8, KL objective, seeds 0-2", and "of our code". The reproducibility paragraph ("anonymised archive available to reviewers on request") is fine; consider giving an anonymous URL instead, which reviewers prefer.
- Hardware line "4x RTX 2080 Ti" is harmless.

### P3. Tone (overclaiming words)

- Conclusion: "invisible to fidelity metrics" contradicts the body ("not demonstrated", underpowered). Replace "invisible to fidelity metrics" by "not located by the fidelity statistics we tried".
- Discussion: "A reconstruction that passes standard fidelity checks can lose up to about 60%..." The paper never shows a specific dictionary that "passes" a threshold; the main text shows no FVU/CE numbers for the dip layers. Either show them (add FVU and CE at the Gemma 3 L15 cell in the Behaviour paragraph) or rewrite: "A reconstruction with ordinary FVU and CE can lose up to about 60% ... (capture 0.37-0.39 at layer 15, FVU = X)". The same applies to the Fidelity paragraph: "A dictionary passing standard checks can have capture 0.37-0.39".
- "no common gain can do" (Sec. 5, contrasts) -> "which a common gain would not produce".
- "essentially all flips" (Sec. 4; flip capture 1.02-1.03) -> "all flips (flip capture 1.02 and 1.03)". Likewise abstract "so we do not attribute" is fine.
- "directly" in the abstract ("We measure this directly") -> "We measure this causally".
- Sec. 6: "explains the step-size shape" in abstract/intro is fine since the compressive caveat sits next to it in the intro; add the same caveat to the abstract's last sentence: "explains the shape of the step-size curve, though other compressive readouts would too".
- "this is a general property of thresholded codes shown on production dictionaries" (Sec. 6) overclaims from one Gaussian toy plus two dictionary families; change to "consistent with a general property of thresholded codes".
- "is as large at the dip layers (0.39) as at layers 9-11 (0.39), so the atlas dip is mostly a shift of one curve" is a post hoc reading on 4-6 layers; add "(post hoc)".
- Related work: "to our knowledge step-size dependence has not been shown" is properly hedged; keep.

### P4. Undefined symbols and terms on first use (main text)

| symbol/term | where | fix |
|---|---|---|
| $P_U$ | Fig. 1, eq. 1 | add to Setup "Subspace": "$P_U$ is the orthogonal projector onto $U$" |
| $\ell_A,\ell_B$ | eq. 1 | "the logits of the two candidate answers (A's and B's)" |
| $D$ clash | Sec. 2 uses $D=\ell_A-\ell_B$; Sec. 6 uses $\hat x=D\,f(x)$ (decoder) and Setup uses $W_d$; $B$ is both prompt B and the matrix $B=\mathrm{Cov}(\hat x,x)\Sigma^{-1}$ | rename the logit difference to $\Delta\ell$ (or $\lambda$), use $W_d$ in Sec. 6, rename the slope matrix to $G$ |
| $\Phi,\varphi,\tau,\mu,\sigma$ | Sec. 6 | "($\Phi,\varphi$: standard normal cdf and pdf; $\mu,\sigma$: mean and sd of $z_i$ under the shift)" |
| $d$, $W_{\lin}$, $m$ | Table 1, Isotropy | $d$ = residual width; $W_{\lin}$ = the ridge matrix; $m$ = generic-text mean |
| FVU, CE | Sec. 3 | expand at first use: "fraction of variance unexplained (FVU), cross-entropy (CE) increase when splicing $\hat x$ in" |
| layer-cluster interval | Sec. 3 on | add a sentence in Setup: "Intervals are 95% bootstraps over layers (clusters), then cells within layers; 'task-cluster' resamples tasks." |
| $\gamma_{\text{whole}}$, $\gamma_{\text{no thr.}}$ | Sec. 6 "does not explain" | define or move the clause to the appendix; at present it is unintelligible in the main text |
| "span-pooled", "context rows", "last row" | Sec. 3 "Where the loss sits" | one clause: "rows are token positions; the answer is read at the last row" |
| "refusal", "add-chain" | Sec. 5 "58 cells (54 + 4 refusal)", Setup | add-chain is only listed; refusal appears from nowhere. Drop "plus 4 refusal" or define the refusal task in Setup |
| $\Delta_{\lin}$, $\Delta$FVU | end of Sec. 5 | "$\Delta_{\lin}$ is lin's capture gain and $\Delta$FVU the FVU it removes" |
| "dip layers" | Sec. 4 | defined only in the Fig. 3 caption; define in text: "dip layers (Gemma 3 L13/15/17, Gemma 2 L12/18)" |
| "layers 0-3", "L15", "G3" | throughout | fine; "G2/G3" appear only in appendix captions; define in the first appendix caption (done in `tab:index`) |
| "effective layers" | defined (good) | |
| "Spearman 0.92 over 24 cells, 0.97 over 12" | Sec. 3 | say what the 12 is ("per-layer means") |

### P5. Abstract: trim to fit column 1

The abstract currently overflows one word ("explain.") into column 2 of page 1. Trim 25-40 words; the intro already repeats the flip numbers, per-layer ranges and the band percentages. Ready to paste (about 215 words, down from about 260):
```latex
\begin{abstract}
Circuit analyses increasingly run a language model on a sparse autoencoder's (SAE) reconstruction $\hat x$ of the residual stream $x$, but standard fidelity checks say little about whether the variable the model uses for a task survives.
We measure this causally. For each task we find a rank-8 causal subspace $U$ and define \emph{capture} as the answer-logit effect of writing back only the SAE's reconstruction of $U$, divided by the effect of the true write-back (capture $=1$: nothing lost).
On Gemma~2~2B and Gemma~3~1B with Gemma Scope and Gemma Scope~2 JumpReLU dictionaries, capture is well below 1 and depends on depth and model: on Gemma~3 it falls from $\ge0.9$ at layers 0--3 to $0.37$--$0.39$ at layer~15 for people--cities and object tracking.
The loss depends on the \emph{size} of the step: doubling the natural step recovers 86--90\% of the logit effect and a quarter step only 53--63\%, whereas a constant shrinkage factor would give a flat curve.
We did not demonstrate that any label-free fidelity statistic locates the loss (the test is underpowered).
A label-free ridge regression from the encoder input $x$ to the reconstruction error raises capture by $+0.29$; the same ridge on the active codes or on $\hat x$ lowers it.
The repair is nearly isotropic: one scalar re-insertion of $x$ matches the full linear map, and ridges on bands other than the dead zone recover much of the gain, so we do not attribute the loss to the JumpReLU dead zone.
A regression-dilution account of thresholded codes explains the shape of the step-size curve, though other compressive readouts would too.
\end{abstract}
```
Removed: the flip percentages (kept in the intro), "per layer 0.73-1.0", "averaged over the layers we test" (kept in Sec. 4), the 72-80%/35-52% band numbers, "rank law". If the abstract still spills by a line after the P1 edits (the abstract float is the only text in column 1 below the title), drop "for people--cities and object tracking".

Reading flow of the abstract: sentence 1 = motivation, 2-3 = definition and headline, 4 = second headline, 5 = negative result (place it after the repair sentences if you want the positive findings together: 6-7 then 5), 8 = theory. Consider swapping 5 to the end, since "We did not demonstrate..." directly after the step-size result interrupts the repair story.

### P6. Layout and float placement

- Intro "What we find" item 1 gives the same two flip numbers as the Behaviour paragraph and the (trimmed) abstract; keep them in only two of the three places.
- Page 2 starts with Fig. 1 then half a page of text and Table 1; page 3 starts with the atlas figure: float order is correct. There is a white gap of about 5 lines under Fig. 2 (p.3) and under Table 3 on p.4; acceptable. If the abstract trim shortens page 1, check that Fig. 1 does not slip to page 3 (it is `figure*[t]`, so it can only go to the top of p.2 or p.3).
- Section numbering shows "Section 3" for the atlas etc. via `noabbrev` cleveref; fine and consistent.
- Appendix: `\begin{table}[h]` gives "float specifier changed to ht" warnings; harmless. Remaining 0.96 pt overfull rows in the hypothesis ledger: change the first column width by -0.1 cm.
- Raw column identifiers in generated appendix tables (g_whole, g_both, g_switch, n_switch, s_star, lin_pred, das1/das8/diffmean, `entity_track`, `ioi_control`, `people_cities`, `add_chain`) with unescaped underscores displayed as in code. In `make_appendix_tables.py` apply one rename map: `{"people_cities":"people--cities","entity_track":"object tracking","ioi_control":"IOI","add_chain":"add-chain","g_whole":r"$\gamma_{\rm whole}$","s_star":r"$s^*$","das8":"DAS-8","das1":"DAS-1","diffmean":"diff.\ of means"}`. Tables 22-24 captions should define each gamma. The main text calls the task "object tracking" while appendix tables say `entity_track`: unify.
- Mixed `Tab.~\ref` (appendix) versus cleveref "Table N" (main): switch the appendix to `\cref`.
- Unreferenced items: Fig. 1 is never cited in the text. Add to the intro: "...passes through the SAE (\cref{fig:method}; definitions in \cref{sec:setup})" at the end of the intro paragraph, and cite `\cref{sec:setup}` there. The `app:*` section labels are fine to leave unreferenced, but `app:ladder`, `app:neg`, `app:char`, `app:fid`, `app:scaling` should each be cited once from main text so readers know where to look (for example "details in \cref{app:ladder}" at the end of Sec. 5).

### P7. Appendix spot check (pp. 8, 17, 24 rendered, others scanned)

Fine: tables fit, captions are above tables, numbers are formatted, no overflow other than the reference URLs. The index table (Table 4) is the one place where internal labels (P-numbers, PRISM) dominate; see P2. Tables 22-24 and 31-34 still need the column renames above.

## 3. What the remaining ~1.6 pages should add (ranked by expected reviewer value)

1. **A theory figure that overlays the Gaussian-toy prediction on the measured step-size curve (about 0.3 page, figure* or single column).** At present Sec. 6 is a dense paragraph of formulas with no picture, and reviewers will ask "does the model quantitatively fit?". Panel (a): per-feature expected gain $\Phi(u)+\tau\varphi(u)$ versus step size for three values of $u$. Panel (b): the toy's capture versus $p$ (96-d Gaussian toy that already exists, per the appendix) against the production mean curves (blue and orange from Fig. 3) with a flat dashed line for "constant shrinkage". This is the strongest way to turn "heuristic" into "supported" and costs no new experiments if the toy outputs exist. Ready caption:
```latex
\begin{figure}[t]\centering
\includegraphics[width=\columnwidth]{figs/fig_toy.pdf}
\caption{Regression dilution in a thresholded code. (a) Expected gain per unit shift for a single latent as a function of step size, for latents at three distances $u$ below threshold. (b) Capture versus $p$ in a Gaussian toy (lines) and the Gemma~3 means of \cref{fig:step} (markers); the dashed line is constant shrinkage.}\label{fig:toy}\end{figure}
```
2. **A forest plot of the readout contrasts (about 0.25 page).** The first paragraph of Sec. 5 packs seven signed numbers with intervals into prose. Replace it with one horizontal-interval figure: rows lin, isot, slin, mirror, far, random half, near, clin, linxh, rlin, plin, with the layer-cluster interval, one panel per model, a vertical line at 0. Then cut the paragraph to three sentences and move the "Controls" arm-by-arm numbers (l.124, 17 numbers) to the appendix table (they are already in `tab_arms`). This also makes Fig. 4 and Table 3 partly redundant: keep Table 3 (shares) and Fig. 4 (levels), drop the numeric paragraph.
3. **A setup table (about 0.15 page, single column).** Models, dictionaries (width, mean $L_0$), layers, tasks, number of cells, pairs per cell, DAS seeds. Replaces the scattered numbers in "Models and dictionaries", "Tasks and pairs" and Sec. 3/4/5 headers ("252 cells", "54 cells", "9 cells", "6 layers"). Reviewers currently have to reassemble the denominators.
```latex
\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Experimental setup. A cell is (model, dictionary, layer, task).}\label{tab:setup}
\begin{tabular}{@{}lcc@{}}\toprule
 & Gemma 2 2B & Gemma 3 1B\\\midrule
dictionary & Gemma Scope 16k (65k) & Gemma Scope 2 (small/denser $L_0$)\\
mean $L_0$ & $\approx80$ & $\approx22$ / denser\\
layers (atlas) & 2--24, even & 0--25\\
tasks & PC, OT, IOI, add-chain & PC, OT, IOI\\
pairs per cell & 150 test (OT: up to 450) & 150 test\\
DAS & rank 8, KL, 3 seeds & rank 8, KL, 3 seeds\\
cells: atlas / step / readouts & X / X / 6 & X / X / 9\\\bottomrule
\end{tabular}\end{table}
```
(fill the X from the atlas and titration tables).
4. **Show the fidelity numbers next to capture (about 3 lines or one small table).** The paper's headline contrast is "ordinary fidelity versus poor capture", but the main text never prints an FVU or CE number. Add one row per model at the dip layer: FVU, CE increase, relative error, capture, flip capture. This directly supports the Discussion claim and fixes the "passes standard checks" overclaim (P3).
5. **One more sentence block per section opening** (r3's suggestion, still unapplied): each section starts with the question it answers and ends with the hand-off ("Capture is low; is the loss a fixed factor? Sec. 4"). About 0.1 page in total; it raises readability scores more than any additional result.
6. **A short limitations-to-future-work hook**: the one thing reviewers will ask is a cheaper, label-free way to predict where capture is low. Leave it as in Sec. 9 (not established) but mention in two sentences what would be tested (alpha_isot versus capture across layers). Do not add the unrun experiment.
7. **Do not add** more tables of numbers to the main text; the page is already number-dense (Sec. 5 has about 40 numbers in 25 lines).

Budget check: items 1-4 total about 0.8-0.9 page of float space; with the trimmed Sec. 5 paragraph the Conclusion would end near the top of page 8, which is inside the limit; leave at least 0.3 page of slack for float drift.

## 4. Build checklist after applying fixes

1. `latexmk -pdf main.tex`; confirm that the log has no "Overfull" greater than 1 pt before the appendix (log lines 942 and 958 are the two to clear), and that "References" starts on or before page 8 with Impact Statement above it.
2. `pdftotext main.pdf | grep -i -E "batch|box|queue|pilot|PRISM|P6[0-9]|TODO"` should return nothing.
3. Re-render pages 1-3: abstract must end in column 1, Fig. 1 label clear of the box, Table 1 fully inside the column.
4. `pdfinfo` Author remains "Anonymous Authors"; `strings main.pdf | grep -i -E "/home|prakhar"` empty (currently clean).
