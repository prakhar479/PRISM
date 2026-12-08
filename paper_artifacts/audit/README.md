# Audit reports (2026-12-09)

Eight independent analysis agents (small model, one angle each) re-examined the results from the data, not from the docs. Each file is the agent's own report, unedited. Our reading of them, and every correction that followed, is in `../findings/CONSOLIDATED_FINDINGS.md` (sections 2-4) and `../findings/FINDINGS_CATALOGUE.md` section A7. Treat them as review notes, not as results: where an agent's statement and the tables disagree, the tables win (we re-verified the ones we relied on).

| file | angle | most useful finding |
|---|---|---|
| stats.md | statistical robustness | lin cell CIs (48 / 54 >= 0.15); KL-ft effect at the replicate floor; pooled rho pseudo-replicates tasks |
| consistency.md | cross-experiment consistency | same-cell capture agrees (median 0.005); several headline numbers did not reproduce (S24 8/13, S45 minima) |
| mechanism.md | mechanism synthesis | object tracking's apparent exception is a context-row artefact of the span-wide statistic |
| ladder.md | ladder deep dive | cap_after = 0.61 + 0.56 cap_before; denser dictionaries need less repair |
| depth.md | atlas / depth / models | Gemma 3 dip supported in all tasks; Gemma 2 'no mid dip' wrong for object tracking; sparsity-vs-width not established |
| negatives.md | negative results | k = d sanity exact; generic gains ~1; difference loss not optimising its own target |
| literature.md | novelty / positioning | Engels et al. is the closest prior; the KL fine-tuning reference was wrong |
| reviewer.md | area-chair simulation | the three damaging reviews and the recommended final box |
