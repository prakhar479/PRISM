# Batch 8 results: architecture box (run-b8-1, results/b2-x12-server-run-b8-1; P70 / P71 / PF; analysis/batch8/)

Gemma 2 2B layer 12, 16k, SAEBench suite (one recipe): ReLU+L1, TopK, BatchTopK, JumpReLU, Gated, Matryoshka, P-anneal x two L0 + Gemma Scope JumpReLU; 3 tasks, shared DAS subspaces. Scripts: analysis/batch8/arch.py, arch_stats.py; paper/make_arch_table.py.

Verdicts (readings in docs/NEXT_BATCH8_PLAN.md): A met (all 7 architectures: capture 0.39-0.73 at the lower L0, step-size rise 0.40-0.66); B met for the six non-ReLU architectures (7/7 L0 pairs, +0.05..+0.14; matched-L0 spread 0.02-0.03 vs 0.07-0.09 across L0), not with ReLU+L1; C NOT met (TopK, no learned threshold, rises as much as JumpReLU: 0.49/0.45 vs 0.50/0.42); D met (isot gain / lin gain 1.16-1.47 everywhere); E not the case.
Numbers: capture at natural step 0.394-0.796; quarter step 0.26-0.58; double step 0.92-0.98; ReLU+L1 0.39/0.53 (0.26-0.31 below JumpReLU at similar L0); Gemma Scope 0.796 vs suite JumpReLU 0.791. Capture vs realised L0 (13, no ReLU+L1) rho 0.82; vs FVU -0.83; vs CE increase -0.86; with all 15: FVU -0.87, CE -0.91, L0 0.46 (p .08).
Caveats: one layer/width, one training seed per dictionary (pair-bootstrap intervals only), L0 >= 40, FVU and L0 move together; best dictionary still loses 0.2.
Paper: title now "Sparse Autoencoders Shrink Small Causal Steps"; new Sec. 6 (sec:arch) and appendix app:arch; dead-zone language demoted to "sparse codes" (TopK behaves like JumpReLU).
