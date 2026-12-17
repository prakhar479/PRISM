#!/usr/bin/env python
"""Gain-matched write-back and the gain-as-predictor test (batch 9; readings G3-G5 of docs/NEXT_BATCH9_PLAN.md).

  G3/G4  P76 / P77: capture of the feature-only write-back scaled by s = 1/gamma (interpolated on the measured scales 1, 1.25, 1.5, 2, 3) against the unscaled capture, with gamma from
         (a) the generic perturbation probe (TS/perturbation_gain.csv, direction family and step rho as given) and (b) the real pair differences (PG/gain_probe.csv, group 'all', gamma_whole)
  G5     capture per dictionary (P70 / P72 / P73 / P74 / P75 natural step, task-mean) against the generic gain: Spearman across dictionaries, and within layer / within width.
usage: python gain_matched.py <runs dir> <out dir> [--rho 0.1] [--family diff]"""
import argparse, glob, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
ap = argparse.ArgumentParser(); ap.add_argument("runs"); ap.add_argument("out"); ap.add_argument("--rho", default="0.1"); ap.add_argument("--family", default="diff")
a = ap.parse_args()
S = np.array([100, 125, 150, 200, 300])
pd.set_option("display.width", 250)

def manifests(kind):
    out = []
    for m in glob.glob(f"{a.runs}/{kind}/*/manifest.json"):
        out.append((m, json.load(open(m))))
    return out

def pgp():
    fr = []
    for m, j in manifests("TS"):
        f = m.replace("manifest.json", "perturbation_gain.csv")
        if (j.get("config") or {}).get("name") == "perturbation_gain" and glob.glob(f):
            fr.append(pd.read_csv(f))
    return pd.concat(fr).drop_duplicates("dict") if fr else pd.DataFrame(columns=["dict"])

def gp(exp):
    """Pair gains of THIS experiment's own probe run only (the bundle also holds the probes of earlier batches, whose pair selections differ: mixing them duplicated cells)."""
    fr = []
    for m, j in manifests("PG"):
        if not str((j.get("config") or {}).get("source_config", "")).endswith(f"/{exp}.yaml"):
            continue
        t = pd.read_csv(m.replace("manifest.json", "gain_probe.csv")); fr.append(t[t.group == "all"] if "group" in t else t)
    return pd.concat(fr) if fr else pd.DataFrame(columns=["task", "layer", "dict", "gamma_whole"])

def per_pair(exp):
    fs = glob.glob(f"{a.runs}/{exp}/*/per_pair.parquet")
    return pd.read_parquet(fs[0], columns=["pair_id", "task", "layer", "sae", "condition", "estimator", "logit_A", "logit_B", "f_pilot"]) if fs else None

def eff(g, cond, ids, cb):
    x = g[(g.condition == cond) & g.estimator.str.startswith("das8")]
    return x.groupby(["estimator", "pair_id"]).D.mean().unstack(0).reindex(ids).sub(cb, axis=0).mean(1).mean() if len(x) else np.nan

def cells(exp):
    d = per_pair(exp)
    if d is None: return pd.DataFrame()
    d = d[d.f_pilot.astype(bool) & ~d.sae.str.contains("__")].copy(); d["D"] = d.logit_A - d.logit_B
    rows = []
    for (task, layer, sae), g in d.groupby(["task", "layer", "sae"]):
        cb = g[g.condition == "clean_B"].drop_duplicates("pair_id").set_index("pair_id").D; ids = cb.index
        et = eff(g, "full_along_U", ids, cb)
        caps = [eff(g, "feat_A_along_U" if s == 100 else f"feat_A_along_U_s{s}", ids, cb) / et for s in S]
        rows.append(dict(exp=exp, task=task, layer=int(layer), sae=sae, **{f"cap_s{s}": c for s, c in zip(S, caps)}))
    return pd.DataFrame(rows)

P = pgp()
col = f"gamma_{a.family}_{a.rho}"
res = []
for exp in ("P76", "P77"):
    c = cells(exp)
    if c.empty: continue
    if len(P) and col in P: c = c.merge(P[["dict", col]].rename(columns={"dict": "sae", col: "gamma_generic"}), on="sae", how="left")
    G = gp(exp)
    if len(G): c = c.merge(G[["task", "layer", "dict", "gamma_whole"]].rename(columns={"dict": "sae", "gamma_whole": "gamma_pairs"}), on=["task", "layer", "sae"], how="left")
    for src in ("gamma_generic", "gamma_pairs"):
        if src not in c: continue
        s0 = 100 / c[src]
        c[f"cap_gm_{src}"] = [np.interp(s, S, [r[f"cap_s{k}"] for k in S]) for s, (_, r) in zip(s0, c.iterrows())]
        c[f"outside_{src}"] = (s0 < 100) | (s0 > 300)
    res.append(c)
if res:
    C = pd.concat(res); C.to_csv(f"{a.out}/gain_matched_cells.csv", index=False)
    print(f"== G3/G4: capture at the unscaled step and at s = 1/gamma ({len(C)} cells; rho={a.rho}, family={a.family})")
    for exp, g in C.groupby("exp"):
        print(exp, f"base mean {g.cap_s100.mean():.3f}  mean|cap-1| {(g.cap_s100 - 1).abs().mean():.3f}")
        for src in ("gamma_generic", "gamma_pairs"):
            k = f"cap_gm_{src}"
            if k in g:
                ok = g[k].notna()
                print(f"   {src:14s} matched mean {g[k].mean():.3f}  mean|cap-1| {(g[k] - 1).abs().mean():.3f}  share within 0.15 of 1: {((g[k] - 1).abs() <= 0.15)[ok].mean():.2f}  scale outside the measured range: {g[f'outside_{src}'].mean():.2f}")
    allc = C
    for src in ("gamma_generic", "gamma_pairs"):
        k = f"cap_gm_{src}"
        if k in allc:
            ok = allc[k].notna()
            r = ((allc[k] - 1).abs()[ok].mean(), (allc.cap_s100 - 1).abs()[ok].mean(), ((allc[k] - 1).abs() <= 0.15)[ok].mean())
            print(f"POOLED {src}: mean|cap-1| matched {r[0]:.3f} vs unscaled {r[1]:.3f} (ratio {r[1] / r[0]:.2f}); share within 0.15: {r[2]:.2f}")
else:
    print("no P76/P77 data")

print("\n== G5: capture (natural step, task-mean) vs generic gain across dictionaries")
rows = []
for exp in ("P70", "P72", "P73", "P74", "P75"):
    d = per_pair(exp)
    if d is None: continue
    d = d[d.f_pilot.astype(bool) & ~d.sae.str.contains("__")].copy(); d["D"] = d.logit_A - d.logit_B
    for (task, sae, layer), g in d.groupby(["task", "sae", "layer"]):
        cb = g[g.condition == "clean_B"].drop_duplicates("pair_id").set_index("pair_id").D; ids = cb.index
        rows.append(dict(exp=exp, task=task, sae=sae, layer=int(layer), cap=eff(g, "feat_A_along_U", ids, cb) / eff(g, "full_along_U", ids, cb)))
if rows and len(P) and col in P:
    Z = pd.DataFrame(rows).groupby(["exp", "sae", "layer"], as_index=False).cap.mean().merge(P[["dict", col]].rename(columns={"dict": "sae", col: "gamma"}), on="sae")
    Z.to_csv(f"{a.out}/gain_vs_capture.csv", index=False)
    for exp, g in Z.groupby("exp"):
        print(f"{exp}: n={len(g)} Spearman(gamma, capture) = {spearmanr(g.gamma, g.cap)[0]:.2f}; mean |gamma - capture| = {(g.gamma - g.cap).abs().mean():.3f}")
        if g.layer.nunique() > 1:
            w = [spearmanr(h.gamma, h.cap)[0] for _, h in g.groupby("layer") if len(h) >= 4]
            print(f"      within layer (n={len(w)} layers): median Spearman {np.nanmedian(w):.2f}")
else:
    print("no perturbation_gain / per-pair data yet")
