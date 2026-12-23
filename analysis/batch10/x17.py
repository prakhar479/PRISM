#!/usr/bin/env python
"""P85 (skip baseline, reading 7) and, post hoc, which label-free dictionary statistic ranks natural-step capture ACROSS training recipes at Gemma 2 layer 12.
usage: python analysis/batch10/x17.py   (needs results_all/, scripts/collect_results.py)"""
import glob
import numpy as np, pandas as pd
from scipy.stats import spearmanr
rng = np.random.default_rng(0); OUT = "analysis/batch10/x17"
pd.set_option("display.width", 220)
f = glob.glob("results_all/raw/P85/*/per_pair.parquet")[0]
d = pd.read_parquet(f, columns=["pair_id", "task", "layer", "sae", "condition", "estimator", "logit_A", "logit_B", "f_pilot"])
d = d[d.f_pilot.astype(bool)].copy(); d["D"] = d.logit_A - d.logit_B
PS = (25, 50, 100, 200)
NM = lambda feat, p: (("feat_A_along_U" if p == 100 else f"feat_A_tit_s{p}") if feat else ("full_along_U" if p == 100 else f"full_along_U_s{p}"))
kind = lambda s: "skipft" if "skipft" in s else "klft" if "klft" in s else "gemmascope"
rows = []
for (task, layer), g in d.groupby(["task", "layer"]):
    ids = g[g.condition == "clean_B"].drop_duplicates("pair_id").set_index("pair_id").D
    E = {}
    for sae, gs in g.groupby("sae"):
        for feat in (True, False):
            for p in PS:
                x = gs[(gs.condition == NM(feat, p)) & gs.estimator.str.startswith("das8")]
                E[(kind(sae), feat, p)] = x.groupby(["estimator", "pair_id"]).D.mean().unstack(0).reindex(ids.index).sub(ids, axis=0).values
    cap = lambda k, p, i: np.mean(E[(k, True, p)][i].mean(0) / E[(k, False, p)][i].mean(0))
    n = len(ids); boot = [rng.integers(0, n, n) for _ in range(1000)]
    r = dict(task=task, layer=int(layer), n=n)
    for name, fn in [(f"cap{p}_{k}", lambda i, k=k, p=p: cap(k, p, i)) for k in ("gemmascope", "klft", "skipft") for p in (25, 100)] + \
                    [(f"rise_{k}", lambda i, k=k: cap(k, 200, i) - cap(k, 25, i)) for k in ("klft", "skipft")] + \
                    [(f"skip_minus_klft_{p}", lambda i, p=p: cap("skipft", p, i) - cap("klft", p, i)) for p in (25, 100)]:
        r[name] = fn(np.arange(n))
        if name.startswith(("rise", "skip_")): r[name + "_lo"], r[name + "_hi"] = np.percentile([fn(i) for i in boot], [2.5, 97.5])
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/skip_cells.csv", index=False)
print("== P85 skip baseline (same pairs, same subspaces; 95% pair bootstrap)"); print(R.round(3).T.to_string(header=False))
for c in ("skip_minus_klft_25", "skip_minus_klft_100", "rise_skipft", "rise_klft"):
    print(f"{c:20s} mean {R[c].mean():+.3f}  cells > 0: {(R[c] > 0).sum()}/{len(R)}  CI excludes 0: {(R[c + '_lo'] > 0).sum()}/{len(R)}")

# ---------------- which statistic ranks capture across recipes? Gemma 2 L12 16k, three tasks
F = pd.concat([pd.read_csv(p) for p in glob.glob("results_all/raw/PF/*/fidelity.csv")])
F = F[(F.layer == 12) & (F.width.astype(str) == "16k") & F.addon.isna() & ~F["dict"].str.contains("pca")].drop_duplicates("dict")     # sparse dictionaries only
C = pd.read_csv("results_all/cells.csv"); C = C[(C.role == "canonical") & (C.family == "das8v2_kl") & (C.addon == "none") & (C.layer == 12) & C.task.isin(["add_chain", "people_cities", "entity_track"])]
def recipe(n): return "from scratch" if "topkscr" in n else "skip" if "skipft" in n else "KL fine-tune" if "klft" in n else "public suite" if "_sb_" in n else "Gemma Scope"
rows = []
for name, row in F.set_index("dict").iterrows():
    short = name if name in set(C.dictionary) else None
    if short is None: continue
    g = C[C.dictionary == short]
    g = g.assign(no_tit=g.cap_25.isna()).sort_values(["no_tit", "exp"]).drop_duplicates("task")     # the copy with a titration if there is one
    if len(g) < 3: continue
    rows.append(dict(dictionary=name, recipe=recipe(name), cap_25=g.cap_25.mean(), cap_100=g.cap_100.mean(), fvu=row.fvu, ce_delta=row.ce_delta, l0=row.l0, gamma_generic=row.gamma_generic))
T = pd.DataFrame(rows); T.to_csv(f"{OUT}/l12_recipes.csv", index=False)
print(f"\n== CAPTURE vs label-free statistics, Gemma 2 layer 12, {len(T)} dictionaries: {T.recipe.value_counts().to_dict()}"); print(T.sort_values(["recipe", "cap_100"]).round(3).to_string(index=False))
sel = [("all", T), ("without ReLU+L1", T[~T.dictionary.str.contains("standard")])]
for name, g in sel:
    for y in ("cap_25", "cap_100"):
        print(f"{name:16s} n={len(g):2d} {y:7s} Spearman: " + "  ".join(f"{x} {spearmanr(g[x], g[y]).statistic:+.2f}" for x in ("fvu", "ce_delta", "l0", "gamma_generic")))
# the stricter test: fit capture = a + b * statistic on the PUBLIC SUITE only (ReLU+L1 left out), predict every other recipe
fit = T[(T.recipe == "public suite") & ~T.dictionary.str.contains("standard")]
print(f"\n== fit on {len(fit)} public-suite dictionaries, error on the other recipes (capture at p=1)")
for x in ("fvu", "ce_delta", "gamma_generic"):
    b, a = np.polyfit(fit[x], fit.cap_100, 1); res = T.cap_100 - (a + b * T[x])
    out = {r: (res[T.recipe == r].mean(), res[T.recipe == r].abs().max()) for r in ("Gemma Scope", "KL fine-tune", "skip", "from scratch")}
    print(f"{x:14s} suite sd {res[fit.index].std():.3f} | " + " | ".join(f"{r}: mean {m:+.3f}, worst {w:.3f}" for r, (m, w) in out.items()))
