# ACL 2027 (via ARR): plan for the pivot

Source: ACL 2027 first call (https://www.aclweb.org/portal/content/acl-2027-first-call-papers; the official page 2027.aclweb.org/calls/main/ should be re-read before submission). Facts as found on 2026-12-13, to verify:
- **ARR submission deadline: Monday 4 January 2027, 23:59 UTC-12 (AoE).** ACL 2027 commitment date TBD in the call (ARR dates page: 15 March 2027). Conference 17-22 August 2027, Kyoto.
- Long paper: up to **8 pages of content** (9 in the camera-ready), unlimited references and appendix. A dedicated **"Limitations" section is mandatory** (after the conclusion, does not count towards the 8 pages).
- Anonymous, two-way review; **no de-anonymised preprint in the month before submission** (so no arXiv posting from 4 Dec onward; do not post before the reviews).
- ARR policies apply: **Responsible NLP Research checklist** (filled in the ARR form), authorship / citation / ethics policies, multiple-submission rules. Style: `acl.sty` with the `[review]` option (line numbers), `acl_natbib.bst`.
- **Concurrent submission**: ARR forbids submitting the same work to another venue under review at the same time. If the paper goes to ARR on 4 Jan it must NOT also be submitted to ICML 2027 (abstract 14 Jan, paper 22 Jan). Decide before submitting.

## Timeline (three weeks)
| date | what |
|---|---|
| Dec 13-14 | launch queue pilot-x13-server (tag run-b9-1), smoke first; ACL draft v0 (this commit) |
| Dec 15-20 | x13 results arrive (decisive configs first: P73, P72, then P74/P75, P76/P77, PGP, TOY); analyse with analysis/batch9/gain_matched.py and analysis/toy/analyze.py; fill the readings G1-G6, T1-T4 |
| Dec 20-24 | integrate into acl.tex (new sections: gain probe + gain-matched patching, toy; update abstract/title); one review swarm round (reviewers briefed as ACL / ARR reviewers) |
| Dec 25-30 | fix review points; trim main text to 8 pages (move tables to the appendix); Limitations; Ethics; reproducibility statement and anonymised repo (the `release` recipe, anonymising mirror) |
| Dec 31-Jan 2 | proof-read, checklist answers, final compile of the review PDF, check the PDF metadata for author leaks |
| **Jan 3** | submit to ARR (one day of slack before the AoE deadline) |

## Title and the single story (decided 2026-12-13)
**Turn Up the Gain: Sparse Autoencoder Reconstructions Attenuate Small Causal Steps.** The metaphor is also the thesis: a patch routed through an SAE reconstruction is a channel with a gain below one that grows with step size; every experiment is one property of that gain.
Alternatives kept: "Sparse Autoencoders Shrink Small Causal Steps Across Architectures" (plain), "Low-Gain Channels: ..." (too technical), "Turn Up the Gain, and a Label-Free Gain Restores Them..." if G3 holds, which would let the title promise the calibration outright. Avoid "vanish" and "every architecture" (seven at one site).
Spine of the paper (paper/main.tex, shared with acl.tex): 1 gain far below one and hidden from fidelity (atlas) -> 2 grows with step size (titration) -> 3 generic and set by sparsity, not architecture (placebo, random subspaces, seven architectures, L0) -> 4 why: sparse codes dilute small steps (regression dilution; ground-truth toy in App.) -> 5 turning it up (oracle 1/capture scale, label-free gain-matched pilot, ridge / scalar re-insertion, what does not work). Sections 3 and 5 take the batch 9 results (P72/P73, P76/P77, PGP) when they arrive.
Ground-truth toy outcome (local 24-unit grid, analysis/toy/local_grid2): readings T1, T2, T4 not met, T3 partly; the toy supports the sign of the step-size dependence (sparse codes rise beyond ~4 std, PCA flat, dense AE falls) and ReLU+L1 being worst, not the size of the effect or a locator. It is reported that way in App. (app:toygt).

## ACL framing (changes from the ICML draft)
- Audience: NLP / LLM-interpretability. Lead with the practical consequence for anyone who patches or steers through an SAE reconstruction (circuit analyses, feature steering, interpretability evals), not with the regression-dilution maths.
- Contribution list (abstract / intro): (1) a causal measure (capture) and the finding that SAE reconstructions shrink small steps; (2) the architecture / sparsity result at fixed model, layer, width and recipe (seven architectures; P72/P73 extend widths and depths); (3) a diagnosis (isotropic, generic, not the dead zone) with a toy that separates sparse codes from compressive readouts; (4) [pending G3-G5] a label-free gain measurement and a gain-matched patch; (5) negative results (fidelity, alpha_isot, fine-tuning do not locate or repair it).
- Mandatory Limitations section is separate from the discussion (done in acl.tex). Responsible NLP checklist: answer in the ARR form: compute (about 600 GPU-hours of 2080 Ti), no human subjects, models and SAEs are public (Gemma, Gemma Scope, SAEBench), licences; release code and per-pair results via the anonymous repository.
- Length: 8 pages of content. The ICML text was written for about 6.5 pages of ICML format; check the page count after each integration and move tables and secondary results to the appendix.
- Keep the ICML build (paper/main.tex) as the fallback; acl.tex is generated from it by paper/make_acl.py (body sections shared; only the preamble, abstract, Discussion / Conclusion / Limitations / Ethics and the bibliography style differ).

## Open items for ACL
- Re-read the official 2027 call and style files (acl.sty here is the current public master) and the ARR reviewer guidelines; check whether the ACL 2027 template changed.
- A few NLP-flavoured additions would help the ACL audience: report results per task type in prose (people-cities, object tracking, IOI, running sum), and one worked example of a patch before / after correction.
- Anonymisation: repo, run archives, PDF metadata, acknowledgements; the `build_release.py` recipe (memory: prism-compute-state).
