#!/usr/bin/env python
"""Hardening of 'depth, not fidelity, predicts capture' on EXISTING data (no new runs): cell-level regression with cluster-bootstrap uncertainty over (model, task) clusters.

    python analysis/batch10/mixed_model.py [--out analysis/batch10]

Cells = (model, task, layer) of the small-step titration (analysis/batch7/titration_le2_cells.csv: cap_25 = capture at a quarter of the natural step, rise2 = capture(2x) - capture(1/4)).
Models: cap_25 ~ depth + task + model (fixed effects), depth = layer / 26 (both models have 26 layers). Reported: depth slope with a cluster bootstrap CI (resampling whole
(model, task) clusters), the within-cluster correlation of cap_25 with depth, a permutation test of depth within clusters, and the minimum detectable slope (80% power, the bootstrap SE).
Fidelity is not in this table: the architecture grid (analysis/batch8/x12/arch_summary.csv) has no per-cell FVU; see the paper's fidelity analysis for that arm."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
N_LAYERS = 26


def design(d):
    X = pd.get_dummies(d[["task", "model"]], drop_first=True).astype(float)
    X.insert(0, "depth", d.layer / N_LAYERS)
    X.insert(0, "const", 1.0)
    return X


def slope(d, y):
    X = design(d)
    beta, *_ = np.linalg.lstsq(X.values, d[y].values, rcond=None)
    return float(beta[list(X.columns).index("depth")])


def within_corr(d, y):
    r = []
    for _, g in d.groupby(["model", "task"]):
        if len(g) > 2 and g[y].std() > 0:
            r.append(np.corrcoef(g.layer, g[y])[0, 1])
    return float(np.mean(r)), len(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "analysis" / "batch10"))
    ap.add_argument("--boot", type=int, default=4000)
    a = ap.parse_args()
    d = pd.read_csv(ROOT / "analysis" / "batch7" / "titration_le2_cells.csv")
    d["cluster"] = d.model + ":" + d.task
    rng = np.random.default_rng(0)
    cl = {k: g for k, g in d.groupby("cluster")}
    keys = list(cl)
    rows = []
    for y in ("cap_25", "rise2", "cap_200"):
        est = slope(d, y)
        bs = []
        for _ in range(a.boot):
            pick = rng.choice(len(keys), len(keys))
            b = pd.concat([cl[keys[i]].assign(cluster=f"{keys[i]}#{j}") for j, i in enumerate(pick)], ignore_index=True)
            try:
                bs.append(slope(b.assign(task=b.cluster.str.split(":").str[1].str.split("#").str[0], model=b.cluster.str.split(":").str[0]), y))
            except np.linalg.LinAlgError:
                continue
        bs = np.array(bs)
        se = float(bs.std())
        perm = []
        for _ in range(2000):                                   # shuffle layers within each cluster
            p = d.copy()
            p["layer"] = d.groupby("cluster").layer.transform(lambda s: rng.permutation(s.values))
            perm.append(slope(p, y))
        pval = float((np.abs(perm) >= abs(est)).mean())
        wc, k = within_corr(d, y)
        rows.append(dict(outcome=y, depth_slope=est, boot_se=se, ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5)), perm_p=pval,
                         within_cluster_corr=wc, n_clusters=k, n_cells=len(d), mdes_80=2.8 * se))
    out = pd.DataFrame(rows)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    out.to_csv(Path(a.out) / "mixed_model_depth.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
