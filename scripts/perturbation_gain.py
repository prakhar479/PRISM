#!/usr/bin/env python
"""Perturbation-gain probe (batch 9): how much of a perturbation survives a dictionary's reconstruction, measured on GENERIC text only (no task data, no labels, no DAS).

    python scripts/perturbation_gain.py --config configs/batch9/P74.yaml [--smoke] [--tiny] [--rows 4000]

For every distinct (layer, dictionary) of the config's cells, on generic residual rows x (the add-on fit rows, first --rows of them) and relative step sizes rho:
    gamma(rho) = sum_i <xhat(x_i + d_i) - xhat(x_i), d_i> / sum_i <d_i, d_i>,      |d_i| = rho |x_i|
for two families of directions d_i:
    iso   an isotropic random direction
    diff  a direction between two generic rows at the same position of different documents (data-shaped: lies in the span the residual stream actually varies in), d_i = rho |x_i| (x_j - x_i) / |x_j - x_i|
gamma = 1: the reconstruction carries the perturbation at full size; gamma < 1: it is too short (Stein / regression-dilution slope when the step is small). The gain-matched arm of P74/P75 multiplies the
feature-space patch by 1/gamma and asks whether capture goes to ~1 (docs/NEXT_BATCH9_PLAN.md, G3/G4); the same numbers predict capture across layers and dictionaries (G5).
Needs the generic caches of the run (stage 1) on the node. Output: <runs_root>/TS/<hash>/perturbation_gain.csv + manifest (exp_id TS, config name perturbation_gain)."""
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
RHOS = (0.03, 0.1, 0.3, 1.0)
FIELDS = ["layer", "dict", "n_rows", "rms_norm", "l0"] + [f"gamma_{k}_{r}" for k in ("iso", "diff") for r in RHOS]


def gain_for(base, x, rhos=RHOS, seed=0, device=None):
    """Gains of one dictionary on generic rows x [N, d] (pure function of (base, x, rhos, seed): the unit-tested core)."""
    import torch
    from harness.sae import decompose
    device = device or torch.device("cpu")
    g = torch.Generator().manual_seed(seed)
    x = x.reshape(-1, x.shape[-1]).float()
    n = len(x)
    xh, _, l0 = decompose(base, x.to(device), device=device)
    norms = x.norm(dim=1, keepdim=True).clamp_min(1e-6)
    u_iso = torch.randn(x.shape, generator=g)
    u_iso = u_iso / u_iso.norm(dim=1, keepdim=True)
    perm = torch.randperm(n, generator=g)
    dd = x[perm] - x
    u_diff = dd / dd.norm(dim=1, keepdim=True).clamp_min(1e-6)
    out = {"n_rows": n, "rms_norm": float(norms.pow(2).mean().sqrt()), "l0": float(l0.float().mean())}
    for name, u in (("iso", u_iso), ("diff", u_diff)):
        for r in rhos:
            d = r * norms * u
            xp, _, _ = decompose(base, (x + d).to(device), device=device)
            resp = (xp.cpu() - xh.cpu())
            out[f"gamma_{name}_{r}"] = float((resp * d).sum() / (d * d).sum())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--profile", default=os.environ.get("HL_PROFILE", "server"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--only-sae", action="append", default=None)
    ap.add_argument("--rows", type=int, default=4000, help="generic rows per dictionary (the first ones of the cached add-on fit rows)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    import torch
    from harness.config import ExpConfig
    from harness.run import Runner, select_cells
    cfg = ExpConfig.load(a.config)
    if a.only_sae:
        import dataclasses
        cfg = dataclasses.replace(cfg, cells=select_cells(cfg.cells, a.only_sae))
    prof = load_profile("dev" if a.tiny else a.profile)
    prof.apply_env()
    R = Runner(cfg, prof, runner_args(a))
    git = provenance.git_state()
    if git["dirty"] and not (a.allow_dirty or a.tiny):
        raise SystemExit("working tree is dirty: commit, or pass --allow-dirty")
    ident = {"exp": "TS", "script": "perturbation_gain", "config": cfg.exp_id, "config_hash": provenance.canonical_hash(cfg.to_dict()), "rows": a.rows, "rhos": list(RHOS), "tiny": a.tiny, "smoke": a.smoke}
    run_hash = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:12]
    run_dir = (REPO_ROOT / "tests" / "_tiny_runs" if a.tiny else prof.root("runs_root")) / "TS" / run_hash
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    done, rows = set(), []
    for cell in cfg.cells:
        sid = R.sae_id(cell.layer, cell.sae)
        if getattr(sid, "addon", "") or (sid.key in done):
            continue
        done.add(sid.key)
        base = R.get_sae(sid)
        r_, _ = R.generic_entries(sid.layer, sid.base() if hasattr(sid, "base") else sid)
        r_.require_complete()
        got, n = [], 0
        for chunk in R._capped_shards(r_, a.rows):
            c = chunk.reshape(-1, chunk.shape[-1])
            got.append(c[: a.rows - n])
            n += len(got[-1])
            if n >= a.rows:
                break
        x = torch.cat(got)
        st = gain_for(base, x, seed=sid.layer)
        rows.append({"layer": sid.layer, "dict": sid.key, **st})
        log.info("%s: gamma iso %s | diff %s", sid.key, " ".join(f"{st[f'gamma_iso_{r}']:.3f}" for r in RHOS), " ".join(f"{st[f'gamma_diff_{r}']:.3f}" for r in RHOS))
    with (run_dir / "perturbation_gain.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (run_dir / "manifest.json").write_text(json.dumps({"exp_id": "TS", "run_hash": run_hash, "status": "complete", "smoke": a.smoke, "tiny": a.tiny, "table": "perturbation_gain.csv",
                                                       "config": {"name": "perturbation_gain", "identity": ident, "source_config": a.config}, "git": git, "packages": provenance.packages(),
                                                       "created": provenance.now(), "wall_time_s": round(time.time() - t0, 1)}, indent=1, default=str))
    log.info("perturbation_gain %s -> %s (%d dictionaries)", run_hash, run_dir, len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
