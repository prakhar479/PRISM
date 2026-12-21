#!/usr/bin/env python
"""Batch 10: does the regression-dilution account predict capture CELL BY CELL on the language models?  (CPU; no model, no labels at evaluation time.)

    python scripts/stein_along_u.py --config configs/batch10/P78.yaml [--smoke] [--tiny] [--rows 4000] [--cov-rows 16000]

For every cell (task, layer, dictionary) with a cached DAS rotation U [d, 8] (the cell's own fits, never trained here) the script measures the gain of the dictionary's reconstruction
along U from GENERIC text only:
    beta_proj   slope of U'x_hat on U'x over generic rows (trace form): the dilution slope in the subspace's own coordinates
    stein_U     tr(U' G U) / k with G = Cov(x_hat, x) (Sigma + lam I)^-1  (Stein's lemma: the expected response of x_hat to a small shift along U for locally Gaussian x)
    fd_<rho>    finite-difference gain: x -> x + rho s u (u a random unit vector in span U, s = the RMS length of the task's true pair difference along U in this cell), response
                projected on U, ratio of sums;  rho = 1/4, 1/2, 1, 2 are the step sizes of the capture titration
so that the predictions can be set against capture at the same four step sizes (analysis/batch10/dilution.py). The only task-dependent inputs are U and s; the rows are generic.
Output: <runs_root>/TS/<hash>/stein_along_u.csv (+ manifest, exp_id TS, config name stein_along_u)."""
import argparse
import csv
import hashlib
import json
import logging
import os
import sys
import time

import numpy as np

import _bootstrap  # noqa: F401

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
from harness import provenance
from harness.profile import REPO_ROOT, load_profile
from threshold_stats import runner_args

log = logging.getLogger("harness")
RHOS = (0.25, 0.5, 1.0, 2.0)
FIELDS = ["task", "layer", "dict", "n_U", "n_rows", "sigma_U", "beta_proj", "stein_U"] + [f"fd_{r}" for r in RHOS]


def along_u_gains(base, x, Us, sigma_U: float, rhos=RHOS, lam: float = 1e-3, seed: int = 0, device=None) -> dict:
    """The three gains of one dictionary along each rotation of `Us` ([d, k] tensors) on generic rows x [N, d]; means over the rotations. Pure function (unit-tested)."""
    import torch
    from harness.sae import decompose
    device = device or torch.device("cpu")
    x = x.reshape(-1, x.shape[-1]).float()
    xh = decompose(base, x.to(device), device=device)[0].cpu()
    xc, hc = x - x.mean(0), xh - xh.mean(0)
    n = len(x)
    Sig = (xc.double().T @ xc.double()) / n
    Cxh = (hc.double().T @ xc.double()) / n
    G = Cxh @ torch.linalg.inv(Sig + lam * float(Sig.diagonal().mean()) * torch.eye(Sig.shape[0], dtype=torch.float64))
    g = torch.Generator().manual_seed(seed)
    out = {"beta_proj": [], "stein_U": []}
    out.update({f"fd_{r}": [] for r in rhos})
    for U in Us:
        U = U.float().cpu()
        k = U.shape[1]
        a, b = xc @ U, hc @ U
        out["beta_proj"].append(float((a * b).sum() / (a * a).sum()))
        Ud = U.double()
        out["stein_U"].append(float(torch.trace(Ud.T @ G @ Ud) / k))
        coef = torch.randn(n, k, generator=g)
        u = (coef / coef.norm(dim=1, keepdim=True)) @ U.T                       # a random unit vector in span U per row
        for r in rhos:
            d = r * sigma_U * u
            xp = decompose(base, (x + d).to(device), device=device)[0].cpu()
            out[f"fd_{r}"].append(float(((xp - xh) * d).sum() / (d * d).sum()))
    return {k: float(np.mean(v)) if v else float("nan") for k, v in out.items()}


GENERIC_DOCS = 160                      # generic documents (128 tokens each, ~20k rows) the script caches itself when the run has no generic residuals


def generic_rows(R, layer: int, n_rows: int):
    """First n_rows generic residual rows at `layer`: the run's own cache when stage 1 built one (configs with add-on cells), otherwise a small cache of this script
    (first GENERIC_DOCS documents, one forward pass on the GPU) under its own corpus key, so P78 / P79 (no add-ons) need no extra stage."""
    import torch
    from harness.model import stages as S
    g = R.generic
    r = R.cache.entry("generic_resid", model=R.spec.key(), corpus=g["hash"], layer=int(layer), skip=g["skip"], site=R.spec.site)
    try:
        r.require_complete()
    except FileNotFoundError:
        key = g["hash"] + f"-stein{GENERIC_DOCS}"
        S.stage1_generic(R.load_model(), R.spec, g["ids"][:GENERIC_DOCS], key, [layer], g["skip"], R.cache, R.budget, R.device)
        r = R.cache.entry("generic_resid", model=R.spec.key(), corpus=key, layer=int(layer), skip=g["skip"], site=R.spec.site)
        r.require_complete()
    got, n = [], 0
    for chunk in R._capped_shards(r, n_rows):
        c = chunk.reshape(-1, chunk.shape[-1])
        got.append(c[: n_rows - n])
        n += len(got[-1])
        if n >= n_rows:
            break
    R.free_model()                                         # the dictionary and the covariance need the card now
    return torch.cat(got)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--profile", default=os.environ.get("HL_PROFILE", "server"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--only-sae", action="append", default=None)
    ap.add_argument("--rows", type=int, default=4000, help="generic rows for the finite-difference gains")
    ap.add_argument("--cov-rows", type=int, default=16000, help="generic rows for the covariance (Stein) estimate")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    import torch
    from harness import tasks as T
    from harness import families as F
    from harness.config import ExpConfig, das_rank
    from harness.model import stages as S
    from harness.run import Runner, select_cells
    cfg = ExpConfig.load(a.config)
    if a.only_sae:
        import dataclasses
        cfg = dataclasses.replace(cfg, cells=select_cells(cfg.cells, a.only_sae))
    prof = load_profile("dev" if a.tiny else a.profile)
    prof.apply_env()
    ra = runner_args(a)
    ra.cpu_only = False                                    # the model forward for the generic rows needs the GPU (queue job gpu: one)
    R = Runner(cfg, prof, ra)
    git = provenance.git_state()
    if git["dirty"] and not (a.allow_dirty or a.tiny):
        raise SystemExit("working tree is dirty: commit, or pass --allow-dirty")
    ident = {"exp": "TS", "script": "stein_along_u", "config": cfg.exp_id, "config_hash": provenance.canonical_hash(cfg.to_dict()), "rows": a.rows, "cov_rows": a.cov_rows,
             "rhos": list(RHOS), "tiny": a.tiny, "smoke": a.smoke}
    run_hash = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:12]
    run_dir = (REPO_ROOT / "tests" / "_tiny_runs" if a.tiny else prof.root("runs_root")) / "TS" / run_hash
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows_out, generic = [], {}
    for cell in cfg.cells:
        sid = R.sae_id(cell.layer, cell.sae)
        if getattr(sid, "addon", ""):
            continue
        rows = R.rows[cell.task]
        _, fl = R.flags(cell.task)
        groups = F.expand(cell.task, cell.eval_families) if cell.eval_families else None
        sel = {f: T.select(rows, fl, "test", f, R.n_test, groups=groups, per_group=True) for f in cfg.filters}
        idx = sorted(set().union(*sel.values()), key=lambda i: (rows[i].get("family", "pilot"), rows[i]["rank"]))
        if len(idx) < 2:
            log.warning("%s L%d: %d usable test pairs: skipped", cell.task, cell.layer, len(idx))
            continue
        sp = S.load_spans(R.spans_entry(cell.task, cell.layer), rows, idx, R.sae_entry(cell.task, cell.layer, sid))
        try:
            R.finalizing = True
            bun = R.bundle(cell.task, cell.layer, sid, cell.fit_families)
            Us = [bun.dirs[e].r(das_rank(e)) for e in cfg.directions.estimators if e.startswith("das") and bun.dirs.get(e) is not None]
        except Exception as ex:  # noqa: BLE001
            log.warning("%s L%d: no cached rotations (%s: %s)", cell.task, cell.layer, type(ex).__name__, str(ex)[:120])
            continue
        if not Us:
            continue
        key = (sid.key,)
        if key not in generic:                                                     # the layer's generic rows, once per dictionary
            generic[key] = (generic_rows(R, sid.layer, max(a.rows, a.cov_rows)), R.get_sae(sid))
        X, base = generic[key]
        dx = (sp.x_A - sp.x_B).double()
        sigma = float(np.mean([float(((dx @ U.double()) ** 2).sum(1).mean().sqrt()) for U in Us]))
        st = along_u_gains(base, X[: max(a.rows, a.cov_rows)], Us, sigma, seed=cell.layer * 131 + 7, device=None if a.tiny else R.device)
        rows_out.append({"task": cell.task, "layer": cell.layer, "dict": sid.key, "n_U": len(Us), "n_rows": len(X), "sigma_U": sigma, **st})
        log.info("%s L%d %s: sigma_U %.2f beta %.3f stein %.3f fd %s", cell.task, cell.layer, sid.key, sigma, st["beta_proj"], st["stein_U"],
                 " ".join(f"{st[f'fd_{r}']:.3f}" for r in RHOS))
    with (run_dir / "stein_along_u.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows_out)
    (run_dir / "manifest.json").write_text(json.dumps({"exp_id": "TS", "run_hash": run_hash, "status": "complete", "smoke": a.smoke, "tiny": a.tiny, "table": "stein_along_u.csv",
                                                       "config": {"name": "stein_along_u", "identity": ident, "source_config": a.config}, "git": git, "packages": provenance.packages(),
                                                       "created": provenance.now(), "wall_time_s": round(time.time() - t0, 1)}, indent=1, default=str))
    log.info("stein_along_u %s -> %s (%d cells)", run_hash, run_dir, len(rows_out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
