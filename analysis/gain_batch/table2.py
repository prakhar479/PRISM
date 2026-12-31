#!/usr/bin/env python3
"""Table 2 with the added baselines, from a scripts/gain_batch.py output folder. No GPU.

    python analysis/gain_batch/table2.py OUT [--old results_all]

Writes OUT/analysis/{reproduction,settings,table2,latents,heldout}.csv. The list of predictors was fixed before the run
(docs/GAIN_BATCH_PLAN.md). Fitted lines are leave-one-(model, task, layer)-out, pooled over the set being reported.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

T = (.1, .3, .5, .7, .9)
FITTED = ["fvu_task", "fvu_diff", "fvu_U", "fvu_generic", "ce_delta_generic", "l0_task"]
FREE = ["one_minus_fvu_U", "gain", "gain_start", "gain_effect_weighted", "rule_plain", "rule_start", "rule"]
KEY = ["preset", "task", "layer"]


def curve(x, col="eff"):
    """Direct response g(p), monotone cubic through the origin and the measured steps. x: rows of one direct route."""
    m = x.groupby("p")[col].mean()
    f = PchipInterpolator(np.r_[0, m.index.values], np.r_[0, m.values], extrapolate=False)
    return lambda s: float(f(s) / m.loc[1.0]) if 0 <= s <= m.index.max() else np.nan


def weighted(x):
    return sum(x[f"n{t}"].sum() for t in T) / sum(x[f"d{t}"].sum() for t in T)


def family(preset):
    """The two halves of the architecture suite are one set; so are the three natural-sentence presets."""
    return "suite" if preset.startswith("suite") else "natural" if preset.startswith("nat_") else preset


def per_pair(P, name):
    """Predict each pair's SAE-routed effect from its own direct response and its own gain (seeds are separate subspaces)."""
    out = []
    for seed, x in P.groupby("seed"):
        sae = x[(x.dictionary == name) & (x.route == "U") & (x.p == 1.0)].sort_values("pair")
        d = x[x.route == "U_direct"].pivot(index="p", columns="pair", values="eff")[sae.pair]
        if not len(sae):
            continue
        g = sum(sae[f"n{t}"].values for t in T) / sum(sae[f"d{t}"].values for t in T)
        f = PchipInterpolator(np.r_[0, d.index.values], np.vstack([np.zeros(d.shape[1]), d.values]), extrapolate=False)
        inside = (g >= 0) & (g <= d.index.max())
        rule = np.where(inside, np.diagonal(f(np.clip(g, 0, d.index.max()))), np.nan)
        direct = d.loc[1.0].values; obs = sae.eff.values
        out.append(pd.DataFrame(dict(obs=obs, rule=rule, gain_only=g * direct, one_ratio=direct * obs.mean() / direct.mean(), scale=direct.mean())))
    return pd.concat(out)


def settings(units):
    out, lat, held, pp = [], [], [], []
    for u in units:
        preset, task, layer = u.name.split("__"); layer = int(layer[1:]); fam = family(preset)
        cells = pd.read_csv(u / "cells.csv"); P = pd.read_csv(u / "pairs.csv.gz")
        gU, gF = curve(P[P.route == "U_direct"]), curve(P[P.route == "full_direct"])
        full = P[(P.route == "full_direct") & (P.p == 1.0)].eff.mean()
        gPr, gC = curve(P[P.route == "U_direct"], "dprob"), curve(P[P.route == "P_direct"])
        for _, c in cells.iterrows():
            name = c.dictionary.split(f"_{c.dictionary.split('_')[1]}_", 1)[1]
            x = P[(P.dictionary == name) & (P.route == "U") & (P.p == 1.0)]
            r = c[FITTED + ["cap_100", "gain", "gain_start", "gain_effect_weighted", "share_U", "das_val", "cap_full"]].to_dict()
            r |= c[["cap_prob", "pca_cap", "pca_share", "pca_gain", "pca_gain_w", "pca_fvu_U"]].to_dict()
            r |= dict(rule_prob=gPr(c.gain_effect_weighted), pca_rule=gC(c.pca_gain_w))
            w = per_pair(P, name)
            err = {k: ((w[k] - w.obs).abs() / w["scale"]).mean() * 100 for k in ("rule", "gain_only", "one_ratio")}
            pp.append(dict(preset=fam, task=task, layer=layer, sae=name, r_rule=w[["rule", "obs"]].corr().iloc[0, 1],
                           r_gain_only=w[["gain_only", "obs"]].corr().iloc[0, 1], **{f"mae_{k}": v for k, v in err.items()}))
            r |= dict(preset=fam, task=task, layer=layer, sae=name, obs=c.cap_100, one_minus_fvu_U=1 - c.fvu_U,
                      rule=gU(c.gain_effect_weighted), rule_plain=gU(c.gain), rule_start=gU(c.gain_start))
            out.append(r)
            for route in ["full"] + [f"{a}{k}" for a in ("top", "fix") for k in (5, 20, 100)]:
                y = P[(P.dictionary == name) & (P.route == route)]
                gw = weighted(y)
                lat.append(dict(preset=fam, task=task, layer=layer, sae=name, route=route, obs=y.eff.mean() / full, gain_effect_weighted=gw,
                                rule=gF(gw), fvu_task=c.fvu_task, fvu_diff=c.fvu_diff))
            for half, other in ((0, 1), (1, 0)):                            # predict one half of the pairs from the other
                a, b = x[x.pair % 2 == half], x[x.pair % 2 == other]
                d = P[(P.route == "U_direct")]; ga = curve(d[d.pair % 2 == half])
                obs = lambda h: P[(P.dictionary == name) & (P.route == "U") & (P.p == 1.0) & (P.pair % 2 == h)].eff.mean() / d[(d.pair % 2 == h) & (d.p == 1.0)].eff.mean()
                held.append(dict(preset=fam, task=task, layer=layer, sae=name, rule_miss=abs(ga(weighted(a)) - obs(other)), halves_differ=abs(obs(half) - obs(other))))
    return pd.DataFrame(out), pd.DataFrame(lat), pd.DataFrame(held), pd.DataFrame(pp)


def loco(df, col, obs="obs"):
    pred = pd.Series(np.nan, index=df.index)
    for _, g in df.groupby(KEY):
        rest = df.drop(g.index).dropna(subset=[col, obs])
        if len(rest) > 2 and rest[col].nunique() > 1:
            b, a = np.polyfit(rest[col], rest[obs], 1); pred[g.index] = a + b * g[col]
    return pred


def errors(df, cols, obs="obs", n_boot=2000):
    """Mean absolute error in points with a bootstrap over (model, task, layer)."""
    rng = np.random.default_rng(0); rows = []
    combos = [g.index for _, g in df.groupby(KEY)]
    for name, pred in cols.items():
        e = (pred - df[obs]).abs() * 100
        boot = [e[np.concatenate([combos[i] for i in rng.integers(0, len(combos), len(combos))])].mean() for _ in range(n_boot)]
        rows.append(dict(predictor=name, mae=e.mean(), lo=np.quantile(boot, .025), hi=np.quantile(boot, .975), n=int(e.notna().sum()), of=len(e)))
    return pd.DataFrame(rows)


def transfer(train, test, col, obs="obs"):
    """A line fitted on the three small models, applied to the 9B model."""
    fit = train.dropna(subset=[col, obs])
    if len(fit) < 3 or fit[col].nunique() < 2:
        return pd.Series(np.nan, index=test.index)
    b, a = np.polyfit(fit[col], fit[obs], 1)
    return a + b * test[col]


def paired(df, pa, pb, obs="obs", n_boot=2000):
    """Mean of |error of pa| - |error of pb| in points (negative: pa is closer), bootstrap over (model, task, layer)."""
    rng = np.random.default_rng(0); d = ((pa - df[obs]).abs() - (pb - df[obs]).abs()) * 100
    combos = [g.index for _, g in df.groupby(KEY)]
    boot = [d[np.concatenate([combos[i] for i in rng.integers(0, len(combos), len(combos))])].mean() for _ in range(n_boot)]
    return d.mean(), np.quantile(boot, .025), np.quantile(boot, .975)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--old", default="results_all"); a = ap.parse_args()
    out = Path(a.out); res = out / "analysis"; res.mkdir(exist_ok=True)
    units = [u for u in sorted((out / "units").glob("*__*__L*")) if not u.name.endswith(".tmp") and (u / "cells.csv").exists()]
    S, L, H, W = settings(units)
    S.to_csv(res / "settings.csv", index=False); H.to_csv(res / "heldout.csv", index=False); W.to_csv(res / "per_pair.csv", index=False)
    other = []                                                              # the same rule on probability and on an untrained subspace
    for label, x in [("three models", S[S.preset.isin(["gemma3", "gemma2", "qwen"])])] + list(S.groupby("preset")):
        x = x.reset_index(drop=True)
        if not len(x):
            continue
        other.append(errors(x, {"rule": x.rule_prob, "gain_effect_weighted": x.gain_effect_weighted}, obs="cap_prob").assign(set=label, what="probability"))
        for what, y in (("PCA subspace, share >= 10%", x[x.pca_share >= .1]), ("PCA subspace, all", x)):
            y = y.reset_index(drop=True)
            if len(y):
                other.append(errors(y, {"rule": y.pca_rule, "gain_effect_weighted": y.pca_gain_w, "gain": y.pca_gain,
                                        "pca_fvu_U (fitted)": loco(y, "pca_fvu_U", obs="pca_cap")}, obs="pca_cap").assign(set=label, what=what, share=y.pca_share.median()))
    if other:
        pd.concat(other).to_csv(res / "robustness.csv", index=False)

    rep = []                                                                # does the rerun reproduce the earlier sweep?
    for pre, folder in (("gemma3", "gemma3_res"), ("gemma2", "gemma2_res"), ("qwen", "qwen_res")):
        f = Path(a.old) / folder / "cells.csv"
        if not f.exists():
            continue
        old = pd.read_csv(f); old["sae"] = [d.split("_", 2)[2] for d in old.dictionary]
        m = S[S.preset == pre].merge(old, on=["task", "layer", "sae"], suffixes=("", "_old"))
        for k in ("cap_100", "gain_effect_weighted", "share_U", "das_val"):
            if len(m):
                diff = (m[k] - m[f"{k}_old"]).abs()
                rep.append(dict(preset=pre, quantity=k, n=len(m), mean_abs=diff.mean(), max_abs=diff.max(), r=np.corrcoef(m[k], m[f"{k}_old"])[0, 1] if len(m) > 2 else np.nan))
    pd.DataFrame(rep).to_csv(res / "reproduction.csv", index=False)

    tables, lats = [], []
    sets = {"three models": S.preset.isin(["gemma3", "gemma2", "qwen"]), **{p: S.preset == p for p in S.preset.unique()}}
    for label, mask in sets.items():
        if not mask.any():
            continue
        x = S[mask].reset_index(drop=True)
        cols = {f"{c} (fitted)": loco(x, c) for c in FITTED if x[c].notna().any()} | {c: x[c] for c in FREE}
        tables.append(errors(x, cols).assign(set=label))
        lm = {"three models": L.preset.isin(["gemma3", "gemma2", "qwen"])}.get(label, L.preset == label)
        for route, y in L[lm].groupby("route"):
            y = y.reset_index(drop=True)
            lats.append(errors(y, {"fvu_task (fitted)": loco(y, "fvu_task"), "fvu_diff (fitted)": loco(y, "fvu_diff"),
                                   "gain_effect_weighted": y.gain_effect_weighted, "rule": y.rule}).assign(set=label, route=route, share=y.obs.mean() * 100))
    t = pd.concat(tables); pairs_ = []
    for label, mask in sets.items():
        if not mask.any():
            continue
        x = S[mask].reset_index(drop=True)
        for other, pred in (("fvu_U (fitted)", loco(x, "fvu_U")), ("one_minus_fvu_U", x.one_minus_fvu_U), ("gain_effect_weighted", x.gain_effect_weighted)):
            m_, lo, hi = paired(x, x.rule, pred)
            pairs_.append(dict(set=label, comparison=f"rule - {other}", diff=m_, lo=lo, hi=hi))
    pd.DataFrame(pairs_).to_csv(res / "paired.csv", index=False)
    nine, small = S[S.preset == "gemma9"].reset_index(drop=True), S[S.preset.isin(["gemma3", "gemma2", "qwen"])].reset_index(drop=True)
    if len(nine) and len(small):
        errors(nine, {f"{c} (line from small models)": transfer(small, nine, c) for c in FITTED if small[c].notna().any()}).to_csv(res / "transfer_9b.csv", index=False)
    t.to_csv(res / "table2.csv", index=False); pd.concat(lats).to_csv(res / "latents.csv", index=False)
    if rep:
        print("Reproduction of the earlier sweep:\n", pd.DataFrame(rep).round(4).to_string(index=False))
    print("\nMean absolute error (points):\n", t.pivot(index="predictor", columns="set", values="mae").round(2).to_string())
    print("\nPer pair (error in % of the mean direct effect):\n", W.groupby("preset")[["mae_rule", "mae_gain_only", "mae_one_ratio", "r_rule"]].mean().round(2).to_string())
    print("\nHeld-out pairs (points):\n", (H.groupby("preset")[["rule_miss", "halves_differ"]].mean() * 100).round(2).to_string())


if __name__ == "__main__":
    main()
