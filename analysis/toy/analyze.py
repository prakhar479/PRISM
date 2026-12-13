#!/usr/bin/env python
"""Analysis of the ground-truth toy (scripts/toy_sparse_shrinkage.py): readings T1-T4 of docs/NEXT_BATCH9_PLAN.md.
usage: python analyze.py <toy_results.csv> <out dir>"""
import sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
src, out = sys.argv[1], sys.argv[2]
d = pd.read_csv(src)
pd.set_option("display.width", 250)
d["rise"] = d["cap_2.0"] - d["cap_0.25"]                 # step 2x vs 1/4x of the natural step (kappa = 1)
d["deficit"] = 1 - d["cap_1.0"]
d["small"] = d["cap_0.0625"]
d["setting"] = d.regime + "/sv" + d.sigma_v.astype(str) + "/n" + d.n_over.astype(str)
sae = d[d.family == "sae"]; ctrl = d[d.family != "sae"]
sp = sae[sae.l0 <= 40]                                    # the sparse regime (realised L0 <= 40, about 6x the true number of active features)
dense_reg = d.regime != "atom"

print("== T1: step-size rise (capture at 2x minus 1/4 of the natural step), by family, dense regimes, SAEs with L0 <= 40 and deficit >= 0.1 at the natural step")
sel = sp[(sp.regime != "atom") & (sp.deficit >= 0.1)]
t1 = pd.concat([sel.groupby("arch").rise.agg(["median", "mean", "count"]), ctrl[(ctrl.regime != "atom") & (ctrl.deficit >= 0.1)].groupby("arch").rise.agg(["median", "mean", "count"])])
print(t1.round(3).to_string())
a = sel.rise; print(f"all sparse architectures pooled: median {a.median():.3f}, share rise>0.01: {(a > 0.01).mean():.2f}, n={len(a)}")
for fam in ("pca", "dense_ae"):
    c = ctrl[(ctrl.arch == fam) & (ctrl.regime != "atom") & (ctrl.deficit >= 0.1)].rise
    print(f"{fam}: median rise {c.median():.3f}, share rise>0.01 {(c > 0.01).mean():.2f}, n={len(c)}")
# matched FVU: for every SAE find controls within +-0.05 FVU in the same setting/seed
rows = []
for (s, sd), g in d.groupby(["setting", "seed"]):
    for _, r in g[(g.family == "sae") & (g.l0 <= 40)].iterrows():
        m = g[(g.family != "sae") & ((g.fvu - r.fvu).abs() <= 0.05)]
        for fam in ("pca", "dense_ae"):
            mm = m[m.arch == fam]
            if len(mm): rows.append(dict(setting=s, seed=sd, arch=r.arch, fvu=r.fvu, rise_sae=r.rise, ctrl=fam, rise_ctrl=mm.rise.mean(), cap_sae=r["cap_1.0"], cap_ctrl=mm["cap_1.0"].mean()))
M = pd.DataFrame(rows); M.to_csv(f"{out}/toy_matched_fvu.csv", index=False)
if len(M):
    print("matched-FVU pairs (SAE vs control within 0.05 FVU): mean rise SAE - control"); print(M.groupby(["ctrl"]).apply(lambda g: pd.Series(dict(n=len(g), rise_sae=g.rise_sae.mean(), rise_ctrl=g.rise_ctrl.mean(), diff=(g.rise_sae - g.rise_ctrl).mean()))).round(3).to_string())

print("\n== T2: small-step capture vs the Stein/regression slope along U (dilution prediction)")
sp2 = sae.assign(err=(sae.small - sae.stein_gain).abs())
print(f"SAEs: median |cap(1/16) - Stein gain| = {sp2.err.median():.3f}, 90th pct {sp2.err.quantile(.9):.3f}; Spearman {spearmanr(sae.small, sae.stein_gain)[0]:.3f}, n={len(sae)}")
print(sp2.groupby("arch").err.median().round(3).to_string())

print("\n== T3: repairs at the natural step (SAEs with deficit >= 0.1, dense regimes)")
r = sel
for k, name in (("cap_1.0", "SAE alone"), ("cap_lin_1.0", "lin"), ("cap_isot_1.0", "isot")):
    print(f"{name:10s} mean capture {r[k].mean():.3f}; median |capture-1| {(r[k] - 1).abs().median():.3f}")
c = ctrl[(ctrl.regime != "atom")]
for fam in ("pca", "dense_ae"):
    x = c[c.arch == fam]; print(f"{fam:8s}: alone {x['cap_1.0'].mean():.3f}, lin {x['cap_lin_1.0'].mean():.3f}, isot {x['cap_isot_1.0'].mean():.3f}")

print("\n== T4: does alpha_isot locate the deficit? Spearman(alpha_isot, deficit), within setting x seed, SAEs")
rows = []
for (s, sd), g in sae.groupby(["setting", "seed"]):
    if len(g) > 4: rows.append(dict(setting=s, seed=sd, n=len(g), rho_alpha=spearmanr(g.alpha_isot, g.deficit)[0], rho_l0=spearmanr(g.l0, g.deficit)[0], rho_fvu=spearmanr(g.fvu, g.deficit)[0]))
L = pd.DataFrame(rows); L.to_csv(f"{out}/toy_locator.csv", index=False)
print(L[["rho_alpha", "rho_l0", "rho_fvu"]].describe().round(2).to_string())
print(f"pooled over settings: alpha_isot {spearmanr(sae.alpha_isot, sae.deficit)[0]:.2f}, L0 {spearmanr(sae.l0, sae.deficit)[0]:.2f}, FVU {spearmanr(sae.fvu, sae.deficit)[0]:.2f}")

print("\n== capture at the natural step by architecture and regime (SAEs with L0 <= 40; mean over settings)")
print(sp.pivot_table(index="arch", columns="regime", values="cap_1.0").round(3).to_string())
print("\nstep curves (mean capture by kappa), SAEs L0 <= 40 dense regimes vs controls:")
ks = [c_ for c_ in d.columns if c_.startswith("cap_") and not c_.startswith(("cap_lin", "cap_isot"))]
tab = pd.concat([sp[sp.regime != "atom"].groupby("arch")[ks].mean(), ctrl[ctrl.regime != "atom"].groupby("arch")[ks].mean()]); print(tab.round(3).to_string())
tab.to_csv(f"{out}/toy_step_curves.csv"); t1.to_csv(f"{out}/toy_rise_by_arch.csv"); d.to_csv(f"{out}/toy_all.csv", index=False)
