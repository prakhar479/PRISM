# Findings by experiment

One row per question. Numbers: `cells.csv` and `tables/`; readings were fixed in `docs/NEXT_*_PLAN.md` before the data where stated. Paper sections are appendix labels.
Experiments before P21 (early audit, protocol check, binding and magnitude probes, error directions, replicates, depth sweep, fine-tuning) are described in `experiments.csv`, summarised in `app:overview` and graded in `docs/CLAIMS_LEDGER.md`.

| experiments | question | headline | verdict | paper |
|---|---|---|---|---|
| P65-P67 | does capture depend on step size? | 0.53 / 0.63 / 0.86 (Gemma 3) and 0.63 / 0.80 / 0.90 (Gemma 2) at p = 1/4, 1, 2 | supported for p <= 2 (post-hoc range); pre-set quadruple-step rule partly failed | sec:step, app:stepsize |
| P70, P71 | architecture or sparsity? | core architectures agree at matched L0; denser captures more (7/7) | supported within one suite | sec:arch, app:arch |
| P72, P73 | other widths and depths | rise in 7 of 7 architectures at 4k and 65k; no rise at Gemma 2 layer 24 | width: supported; "at every depth": refuted | app:gen |
| P74, P75 | do label-free readouts restore capture at every step? | input ridge mean 0.94-1.03; 20% of settings in band | mean: yes; setting by setting: failed | app:gen |
| P76, P77 | does a label-free gain predict the rescaling? | 50% / 60% of settings within 0.15 | partly | app:gen |
| P78, P79 | does the loss persist with the dictionary spliced in? | splice 0.78 vs patch 0.70 | supported | app:splice |
| P80, P81 | steering through the dictionary (mean difference) | IOI only: 0.38 alone, 0.73-0.79 with readouts | limited (one task) | app:splice |
| P88, P89 | a trained steering direction | still IOI only; routed/direct 0.25-0.39 on all four tasks | task-count reading failed | app:splice |
| P82, P83 | natural-language tasks | country-capital rises; number agreement does not (+0.13, -0.29) | failed | app:more |
| P84 | training seeds | seed SD about the size of architecture differences; ours 0.14-0.19 below the suite's FVU line | seed-spread reading failed | app:more |
| P85 | does a trained skip raise small-step capture? | +0.13 to +0.19 at a quarter step over the plain fine-tune (6/6); rise remains; FVU worse | supported | app:more |
| P86, P87 | Gemma 3 4B | 4 of 36 settings ran (memory); rise +0.32 | preliminary only | Limitations |
| SE_P78, SE_P79 (TS tables) | gain along U on generic text ranks capture | rank correlation -0.05 to +0.18 | failed | app:more |
