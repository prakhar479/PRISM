#!/usr/bin/env python
"""Magnitude titration readout (batch 7; docs/NEXT_BATCH7_PLAN.md rule 4).

capture(p) = mean over pairs of [D(feat_A_tit_s<p>) - D(clean_B)] / mean over pairs of [D(full_along_U_s<p>) - D(clean_B)],  D = logit_A - logit_B,
averaged over the rank-8 DAS seeds; p = 100 uses feat_A_along_U / full_along_U. The denominator is the TRUE write-back at the SAME scale (the model's response is not linear in p).
rise = capture(4) - capture(0.25). Pre-registered signature of the dead-zone account: rise >= 0.2 in >= 5 of the 6 dip cells (Gemma 3 L13/15/17 x PC/OT, plus IOI where the gap >= 0.05);
flat (< 0.05) at clean layers. Dilution without a threshold predicts flat curves. Pair bootstrap within cell; layer-cluster CI over cells.

    python scripts/analyze_titration.py --runs <dir with runs/P66 ...> --exps P66:g3 P67:g2 [--also P64:g3 P65:g2] --out out_tit [--boot 500]"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["pair_id", "task", "layer", "sae", "condition", "estimator", "logit_A", "logit_B", "f_pilot"]


def load(root, exp):
    fs = glob.glob(f"{root}/runs/{exp}/*/per_pair.parquet") or glob.glob(f"{root}/{exp}/*/per_pair.parquet")
    if not fs:
        raise SystemExit(f"no per_pair.parquet for {exp} under {root}")
    d = pd.concat([pd.read_parquet(f, columns=COLS) for f in fs])
    d = d[d.f_pilot.astype(bool)].copy()
    d["D"] = d.logit_A - d.logit_B
    d["addon"] = d.sae.str.split("__").str[1].fillna("base")
    return d[d.addon == "base"]


def pcond(prefix, p):
    return {100: "feat_A_along_U" if prefix == "feat" else "full_along_U"}.get(p, f"feat_A_tit_s{p}" if prefix == "feat" else f"full_along_U_s{p}")


def cell_curves(g, ps):
    cb = g[g.condition == "clean_B"].drop_duplicates("pair_id").set_index("pair_id").D
    out = {}
    for pre in ("feat", "true"):
        cols = []
        for p in ps:
            x = g[(g.condition == pcond(pre, p)) & g.estimator.str.startswith("das8")].drop_duplicates(["estimator", "pair_id"])
            cols.append(x.pivot(index="pair_id", columns="estimator", values="D"))
        out[pre] = cols
    ids = cb.index
    for pre in out:
        for c in out[pre]:
            ids = ids.intersection(c.index)
    if len(ids) < 10 or any(c.empty for pre in out for c in out[pre]):
        return None
    ids = np.array(sorted(ids))
    eff = lambda c: (c.loc[ids].values - cb.loc[ids].values[:, None])           # [pairs, seeds]
    return {pre: np.stack([eff(c) for c in out[pre]]) for pre in out}            # [nP, pairs, seeds]


def capture_curve(F, T, idx):
    f, t = F[:, idx].mean(1), T[:, idx].mean(1)                                    # [nP, seeds]
    return (f / t).mean(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--exps", nargs="+", required=True, help="EXP:tag, tag in g3 / g2")
    ap.add_argument("--also", nargs="*", default=[], help="redundant copies (P64:g3 ...): reported separately")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--min-gap", type=float, default=0.05)
    ap.add_argument("--out", default="out_tit")
    a = ap.parse_args()
    ps = [25, 50, 100, 200, 400, 800, 1000]
    rng = np.random.default_rng(0)
    rows = []
    for spec in list(a.exps) + list(a.also):
        exp, tag = spec.split(":")
        d = load(a.runs, exp)
        for (task, layer), g in d.groupby(["task", "layer"]):
            cv = cell_curves(g, ps)
            if cv is None:
                continue
            n = cv["feat"].shape[1]
            pt = capture_curve(cv["feat"], cv["true"], np.arange(n))
            bs = np.stack([capture_curve(cv["feat"], cv["true"], rng.integers(0, n, n)) for _ in range(a.boot)])
            i25, i4 = ps.index(25), ps.index(400)
            rise = pt[i4] - pt[i25]
            lo, hi = np.percentile(bs[:, i4] - bs[:, i25], [2.5, 97.5])
            rows.append(dict(exp=exp, model=tag, task=task, layer=int(layer), n=n, **{f"cap_{p}": pt[i] for i, p in enumerate(ps)},
                             rise=rise, rise_lo=lo, rise_hi=hi, redundant=spec in a.also))
    t = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "titration_cells.csv", index=False)
    lines = ["# Magnitude titration (rule 4)", "", "capture(p) = feat tit / true write-back at the same scale; rise = capture(4) - capture(0.25)", ""]
    for (exp, tag), g in t.groupby(["exp", "model"]):
        lines += [f"## {exp} ({tag})", g.round(3).to_string(index=False), ""]
        main_ = g[g.model == "g3"]
        if tag == "g3" and not g.redundant.iloc[0]:
            dip = main_[(main_.layer.isin([13, 15, 17]))]
            if len(dip):
                k = int((dip.rise >= 0.2).sum())
                lines += [f"dip cells (L13/15/17): rise >= 0.2 in {k}/{len(dip)}  (pre-registered: >= 5 of 6); mean rise {dip.rise.mean():.3f}; clean layers (L9, L22) mean rise "
                          f"{main_[main_.layer.isin([9, 22])].rise.mean():.3f}", ""]
    (out / "TITRATION.md").write_text("\n".join(lines))
    print("\n".join(lines))
    (out / "summary.json").write_text(json.dumps({"n_cells": len(t)}))


if __name__ == "__main__":
    main()
