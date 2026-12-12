# R4 citation audit (checked 2026-12-12 against arXiv abstract pages and web search)

## 1. Verification of the unverified bib entries

| key | verdict | problem |
|---|---|---|
| geiger2023das | metadata correct | Add note: arXiv preprint (v4 Feb 2024), no peer-reviewed venue listed on arXiv. |
| gao2024scaling | incomplete | `Gao, Leo and others`; full author list below. |
| rajamanoharan2024gated | incomplete | `and others`; full list below. |
| bussmann2024batchtopk | correct | Title, authors, id, date (9 Dec 2024) all match. |
| bussmann2025matryoshka | WRONG authors | Real authors are Bussmann, Nabeshima, Karvonen, Nanda. |
| minder2025crosscoders | correct, venue missing | Accepted at NeurIPS 2025. |
| paulo2025transcoders | correct | Title, authors, id match. |
| wright2024suppression | correct, needs URL | AF/LW post, 16 Feb 2024, https://www.alignmentforum.org/posts/3JuSjTZyMzaSeTxKk/addressing-feature-suppression-in-saes |
| gurnee2024pathological | correct, needs date/URL | Post of 29 Mar 2024, https://www.alignmentforum.org/posts/rZPiuFxESMxCDHe4B/sae-reconstruction-errors-are-empirically-pathological |

Other keys seen in passing:
- `engels2025dark` is fine (TMLR 2025, arXiv 2410.14670; arXiv lists "Logan Riggs", TMLR "Logan Riggs Smith"; consistent).
- `makelov2024subspace` is fine (ICLR 2024).
- `lieberum2024gemmascope` is fine.
- Gemma Scope 2 has **no bib entry at all** (see section 3).

### Paste-ready BibTeX (replace everything after the "added for the paper draft" comment)

```bibtex
@misc{geiger2023das,
  title         = {Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations},
  author        = {Geiger, Atticus and Wu, Zhengxuan and Potts, Christopher and Icard, Thomas and Goodman, Noah D.},
  year          = {2023},
  eprint        = {2303.02536},
  archiveprefix = {arXiv},
  note          = {arXiv preprint (v4, Feb.\ 2024; later version appeared in Proc.\ CLeaR 2024)}
}
@misc{gao2024scaling,
  title         = {Scaling and evaluating sparse autoencoders},
  author        = {Gao, Leo and Dupr{\'e} la Tour, Tom and Tillman, Henk and Goh, Gabriel and Troll, Rajan and Radford, Alec and Sutskever, Ilya and Leike, Jan and Wu, Jeffrey},
  year          = {2024},
  eprint        = {2406.04093},
  archiveprefix = {arXiv}
}
@misc{rajamanoharan2024gated,
  title         = {Improving Dictionary Learning with Gated Sparse Autoencoders},
  author        = {Rajamanoharan, Senthooran and Conmy, Arthur and Smith, Lewis and Lieberum, Tom and Varma, Vikrant and Kram{\'a}r, J{\'a}nos and Shah, Rohin and Nanda, Neel},
  year          = {2024},
  eprint        = {2404.16014},
  archiveprefix = {arXiv}
}
@misc{bussmann2024batchtopk,
  title         = {{BatchTopK} Sparse Autoencoders},
  author        = {Bussmann, Bart and Leask, Patrick and Nanda, Neel},
  year          = {2024},
  eprint        = {2412.06410},
  archiveprefix = {arXiv}
}
@inproceedings{bussmann2025matryoshka,
  title         = {Learning Multi-Level Features with {Matryoshka} Sparse Autoencoders},
  author        = {Bussmann, Bart and Nabeshima, Noa and Karvonen, Adam and Nanda, Neel},
  booktitle     = {Proceedings of the 42nd International Conference on Machine Learning ({ICML})},
  year          = {2025},
  eprint        = {2503.17547},
  archiveprefix = {arXiv},
  note          = {VERIFY venue: ICML 2025 is from memory, only the arXiv abstract page was checked; if unsure use @misc}
}
@inproceedings{minder2025crosscoders,
  title         = {Overcoming Sparsity Artifacts in Crosscoders to Interpret Chat-Tuning},
  author        = {Minder, Julian and Dumas, Cl{\'e}ment and Juang, Caden and Chugtai, Bilal and Nanda, Neel},
  booktitle     = {Advances in Neural Information Processing Systems ({NeurIPS})},
  year          = {2025},
  eprint        = {2504.02922},
  archiveprefix = {arXiv}
}
@misc{paulo2025transcoders,
  title         = {Transcoders Beat Sparse Autoencoders for Interpretability},
  author        = {Paulo, Gon{\c{c}}alo and Shabalin, Stepan and Belrose, Nora},
  year          = {2025},
  eprint        = {2501.18823},
  archiveprefix = {arXiv}
}
@misc{wright2024suppression,
  title        = {Addressing Feature Suppression in {SAE}s},
  author       = {Wright, Benjamin and Sharkey, Lee},
  year         = {2024},
  month        = feb,
  howpublished = {{AI} Alignment Forum post, 16 Feb 2024},
  url          = {https://www.alignmentforum.org/posts/3JuSjTZyMzaSeTxKk/addressing-feature-suppression-in-saes}
}
@misc{gurnee2024pathological,
  title        = {{SAE} reconstruction errors are (empirically) pathological},
  author       = {Gurnee, Wes},
  year         = {2024},
  month        = mar,
  howpublished = {{AI} Alignment Forum post, 29 Mar 2024},
  url          = {https://www.alignmentforum.org/posts/rZPiuFxESMxCDHe4B/sae-reconstruction-errors-are-empirically-pathological}
}
```

Additional entries to add (all verified at the abstract-page level unless noted):

```bibtex
@inproceedings{makelov2025principled,
  title     = {Towards Principled Evaluations of Sparse Autoencoders for Interpretability and Control},
  author    = {Makelov, Aleksandar and Lange, Georg and Nanda, Neel},
  booktitle = {The Thirteenth International Conference on Learning Representations ({ICLR})},
  year      = {2025},
  eprint    = {2405.08366}, archiveprefix = {arXiv}
}
@inproceedings{karvonen2025saebench,
  title     = {{SAEBench}: A Comprehensive Benchmark for Sparse Autoencoders in Language Model Interpretability},
  author    = {Karvonen, Adam and Rager, Can and Lin, Johnny and Tigges, Curt and Bloom, Joseph and Chanin, David and Lau, Yeu-Tong and Farrell, Eoin and McDougall, Callum and Ayonrinde, Kola and Till, Demian and Wearden, Matthew and Conmy, Arthur and Marks, Samuel and Nanda, Neel},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning ({ICML})},
  series    = {PMLR}, volume = {267}, year = {2025},
  eprint    = {2503.09532}, archiveprefix = {arXiv}
}
@inproceedings{mueller2025mib,
  title     = {{MIB}: A Mechanistic Interpretability Benchmark},
  author    = {Mueller, Aaron and Geiger, Atticus and Wiegreffe, Sarah and Arad, Dana and Arcuschin, Iv{\'a}n and Belfki, Adam and Chan, Yik Siu and Fiotto-Kaufman, Jaden and Haklay, Tal and Hanna, Michael and Huang, Jing and Gupta, Rohan and Nikankin, Yaniv and Orgad, Hadas and Prakash, Nikhil and Reusch, Anja and Sankaranarayanan, Aruna and Shao, Shun and Stolfo, Alessandro and Tutek, Martin and Zur, Amir and Bau, David and Belinkov, Yonatan},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning ({ICML})},
  series    = {PMLR}, volume = {267}, pages = {45069--45108}, year = {2025},
  eprint    = {2504.13151}, archiveprefix = {arXiv}
}
@techreport{mcdougall2025gemmascope2,
  title       = {Gemma Scope 2 Technical Paper},
  author      = {McDougall, Callum and Conmy, Arthur and Kram{\'a}r, J{\'a}nos and Lieberum, Tom and Rajamanoharan, Senthooran and Nanda, Neel},
  institution = {Google DeepMind},
  year        = {2025},
  url         = {https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior/Gemma_Scope_2_Technical_Paper.pdf},
  note        = {No arXiv id found. PDF dated 16 Sep 2025; release announced 19 Dec 2025. Author order from a search snippet, VERIFY against the PDF}
}
```

(Also `marks2025sparse` and `wang2023interpretability` are already cited; I did not re-audit them.)

## 2. Claims in Related work / Intro vs the sources

1. **Gurnee (inaccurate).** main.tex says Gurnee and Wright & Sharkey "study norm and feature-suppression shrinkage under L1 training". That fits Wright & Sharkey, not Gurnee. Gurnee's post shows that SAE reconstructions change model behaviour (KL) more than random perturbations of matched error size, 2.2-4.5x for residual-stream SAEs. He reports that this is not explained by the norm shrinkage: rescaling to the SAE norm leaves it intact, so the error is directional. Reword to something like: "Gurnee shows SAE error is more damaging than norm-matched random noise and not explained by norm shrinkage". This also puts Gurnee's finding in tension with a pure shrinkage account. Say explicitly that ours is a different object: attenuation of small differences along a subspace, not the norm of x-hat.
2. **Wright & Sharkey (incomplete, and it matters).** They study shrinkage/suppression of activations caused by the L1 penalty (reconstructions below 90% of the norm on Pythia-70m). They fix it by fine-tuning with the sparsity penalty removed (Scale / Decoder / Unrotated Decoder variants). The post also contains a section tying fine-tuning to **regression dilution**. The paper's "regression-dilution account" (abstract, Sec. on dilution) therefore has a direct predecessor that should be cited there, not only in Related work. State what is new: the thresholded, jump-law step-size dependence.
3. **Engels et al. (accurate, one nuance).** "Large and partly linearly predictable" is right. They report that about half the error vector, and over 90% of its norm, is linearly predictable from x. The *nonlinear* part is what drives the CE increase, and the linear part does not. Your `lin` estimator re-inserts the linearly predictable part, so you are in effect saying the linear part matters causally for small steps. That is a **possible tension** with their CE result, so say so in a sentence. Their model is Gemma 2 (main text used 9B layer 20, from the search result).
4. **Paulo et al. / skip (accurate, qualify).** Skip transcoders add an affine skip connection to a transcoder (MLP input to MLP output), and their interpretability is unchanged. Say "skip transcoders (MLP in to out)". Gemma Scope 2 does ship skip-transcoders (blog and model card), and it also ships cross-layer transcoders and crosscoders. If your Gemma 3 dictionaries are residual SAEs, make clear the skip is a different architecture from what you test.
5. **Gemma Scope 2 Matryoshka (supported).** The DeepMind blog credits Matryoshka training. Cite the tech paper to support the sentence "Gemma Scope 2 is Matryoshka-trained". Right now it has no cite. The Gemma Scope 2 model cards say JumpReLU SAEs plus transcoders, so the JumpReLU claim is fine. Intro line 64 currently cites `rajamanoharan2024jumping` and `gemmateam2024gemma2` for Gemma Scope 2, which is wrong: use `mcdougall2025gemmascope2`. Gemma 3 technical report is not in the bib at all, so add the Gemma 3 report, since Gemma 3 1B is used.
6. **Makelov illusion (accurate).** Makelov et al. (ICLR 2024, arXiv 2311.17030) is correct for subspace patching illusions. Separately, Makelov, Lange and Nanda (ICLR 2025) is the principled SAE evaluation paper that finds SAE features less effective than supervised features at control. It is highly relevant and missing.
7. **TopK "implicit threshold" (fine).** Gao et al. introduce TopK to avoid L1 shrinkage. BatchTopK moves to a batch-level threshold, and at inference it uses a learned global threshold, which is JumpReLU-like. The wording is acceptable.
8. **Gated/JumpReLU address "magnitude shrinkage of active latents".** Gated SAEs explicitly separate gate and magnitude to fix shrinkage. JumpReLU's contribution is more about avoiding L1 via L0 training. Fine, but cite as "reduce" rather than "address" if you want to be safe.
9. Line 64 cites `wang2023interpretability` for IOI correctly in form (not re-audited).

## 3. Missing must-cite / should-cite works (with placement)

- **Makelov, Lange, Nanda 2025 (ICLR), principled SAE evals vs supervised dictionaries.** Related work "Causal evaluation", next to `makelov2024subspace`. This is the closest prior causal evaluation of SAE reconstructions and supervised features on IOI.
- **SAEBench (Karvonen et al., ICML 2025).** Related work "Causal evaluation" and in the "What this changes for practice" paragraph: its proxy metrics (reconstruction, sparse probing, etc.) do not include step-size-resolved causal capture, and it finds proxy gains do not reliably carry over to practical performance. This resolves the `\todo` at line 136.
- **MIB (Mueller, Geiger et al., ICML 2025).** Same todo. Its causal-variable-localization track compares featurizers; per the abstract, supervised DAS is best and SAE features do not outperform neurons. It strengthens your motivation and shares the DAS machinery and co-authorship with the DAS paper. Check which SAEs and model sizes it used, and compare the setups before claiming novelty.
- **Gemma Scope 2 technical paper (DeepMind, 2025).** Models and dictionaries paragraph (line 64) and Skips paragraph. No arXiv id found.
- **Gemma 3 technical report** (Gemma Team 2025). Same sentence. Not in bib.
- **Gemma Scope (Lieberum 2024)** is already cited.
- **Marks et al. sparse feature circuits** is already cited as `marks2025sparse`. It introduced SAE error nodes. Mention that error nodes are the object you re-insert, in Related work.
- **Chanin et al. "Feature Hedging" (arXiv 2505.11756)** and other absorption/hedging literature is adjacent (SAE errors from correlated features). Optional, one clause under "SAE error".
- **Possible overlaps from 2026 (read before submission, none looks like a scoop):**
  - Zhang, Liu, Zhu, Jiang, "Strength Controls Change How Interventions Compare Across Sparse Autoencoder Codes", arXiv 2610.26489 (Oct 2026). Intervention *strength* is the central variable, comparing norm matching and output calibration. It does not do a step-size sweep or study attenuation. Closest in spirit; cite and differentiate (they control strength across codes, you measure strength dependence of capture within one code). It is only an abstract-level read, so read the full paper.
  - Li, "Sparse Autoencoder Attribution Graphs Are Decided at the Margin", arXiv 2611.00606 (Nov 2026). Selection changes (features entering or leaving TopK) are a source of first-order prediction failure. The mechanism is related to your threshold/jump account. Cite as related, with a one-clause contrast: theirs is TopK on Pythia-70M, zeroing a feature.
  - Bal, "From Geometric Recovery to Causal Validation: ... Causal Inertness", arXiv 2607.12166 (Jul 2026). SAE features that pass geometric recovery are causally inert under ablation/steering. Loosely related, motivation-level cite.
  - arXiv 2610.15850 and 2607.20596 appeared in search results (SAE feature discovery scores vs interventions; single-token feature causal necessity). I did not open them. Skim for overlap.
  - "Rigorous Interpretation Is a Form of Evaluation" (arXiv 2605.05508, 2026) argues SAE steering is unreliable across inputs. Motivation cite for the practice paragraph. Not opened beyond a search snippet.
- **Scoop check result:** I found no 2025-2026 paper that reports SAE attenuation of small causal-subspace differences with a step-size dose-response, or DAS capture of SAE reconstructions. The searches were by keyword only (shrinkage/attenuation, step size, DAS + SAE, SAEBench, MIB, Gemma Scope 2). Dose-response of steering coefficient is common in the steering literature, so avoid claiming that step-size dependence in general is new. The new part is the claim for the SAE-reconstruction/error-term write-back with the thresholding account. Re-run a search on arXiv listing for "dose-response", "steering coefficient", "SAE error term" a week before submission.

## 4. Edits to suggest in the paper text (not applied)

- Related work, first paragraph: rewrite the Gurnee clause (item 1 above), and cite `wright2024suppression` also at the regression-dilution account in the Discussion.
- Replace the `\todo` at line 136 with SAEBench, MIB and Makelov 2025 sentences.
- Line 64: cite `mcdougall2025gemmascope2` and Gemma 3 report, not `gemmateam2024gemma2`, for Gemma Scope 2 / Gemma 3 1B.
- Add the "linear part has no CE effect in Engels" tension sentence.
- Fix `bussmann2025matryoshka` authors. Removing "and others" from the three bib entries avoids BibTeX showing "et al." for a deliberate shortening in the .bst.
- Remove the comment "fields marked VERIFY" in refs.bib once done. Bib venue for Matryoshka (ICML 2025) is from memory and flagged.
