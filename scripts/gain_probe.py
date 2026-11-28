#!/usr/bin/env python
"""Batch 3 (docs/NEXT_BATCH3_PLAN.md, H-gain): the GAIN of a dictionary's reconstruction on minimal-pair differences, from cached activations.

    python scripts/gain_probe.py --config configs/batch3/P30.yaml                       # real pairs (the cell's test pairs)
    python scripts/gain_probe.py --config configs/batch3/PG.yaml --all-test              # placebo pairs (the answer does not change)
    python scripts/gain_probe.py --config <cfg> --tiny --smoke                           # tests

For each cell (task, layer, dictionary) and the test pairs, with dx = x_A - x_B and dxh = xhat_A - xhat_B over the patched span rows:
    gamma = sum <dxh, dx> / sum <dx, dx>             (1 = the reconstruction carries the difference at full size; < 1 = it is too short)
on (a) the whole difference, (b) random 8-dimensional subspaces (mean and sd over --n-random draws: the gain on a subspace that
carries nothing in particular), each for all rows, the final-token rows and the context rows. The mechanism review of batch 2 found
that capture of a DAS subspace tracks this gain, that the error along the subspace is attenuated signal, and that the deficit also
appears on random subspaces. Run on a PLACEBO set (people_cities_placebo: another person's city changes, the answer does not) it asks
whether the deficit is generic or tied to answer-relevant differences. Needs stages 1 and 2 of the config (spans and x_hat caches);
no model, no GPU. Output: <runs_root>/PG/<run>/{gain_probe.csv, manifest.json}."""
import argparse
import csv
import hashlib
import json
import logging
import os
import sys
import time
import types

import numpy as np

import _bootstrap  # noqa: F401

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
from harness import provenance
from harness.profile import REPO_ROOT, load_profile

log = logging.getLogger("harness")
FIELDS = ["task", "layer", "dict", "group", "n_pairs", "n_rows", "dx_energy_share", "gamma_whole", "gamma_rand_mean", "gamma_rand_sd",
          "gamma_rand_k", "cos_err_dx", "rel_dx_err"]


def gamma_stats(dx, dxh, rows_mask, n_random: int, k: int, seed: int):
    """Ratio-of-sums gain on the whole difference and on random k-dim subspaces, over the rows of `rows_mask` ([M] bool)."""
    import torch
    a, b = dx[rows_mask].double(), dxh[rows_mask].double()
    if len(a) == 0 or float((a * a).sum()) == 0.0:
        return dict(gamma_whole=np.nan, gamma_rand_mean=np.nan, gamma_rand_sd=np.nan, cos_err_dx=np.nan, rel_dx_err=np.nan)
    den = float((a * a).sum())
    whole = float((a * b).sum()) / den
    g = torch.Generator().manual_seed(seed)
    vals = []
    for _ in range(n_random):
        U = torch.linalg.qr(torch.randn(a.shape[1], k, generator=g, dtype=torch.float64))[0]
        pa, pb = a @ U, b @ U
        d = float((pa * pa).sum())
        vals.append(float((pa * pb).sum()) / d if d > 0 else np.nan)
    err = a - b
    cos = float((err * a).sum()) / max(1e-30, float(err.norm()) * float(a.norm()))
    return dict(gamma_whole=whole, gamma_rand_mean=float(np.nanmean(vals)), gamma_rand_sd=float(np.nanstd(vals)),
                cos_err_dx=cos, rel_dx_err=float(err.norm() / a.norm()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--profile", default=os.environ.get("HL_PROFILE", "server"))
    ap.add_argument("--all-test", action="store_true", help="every test row (placebo sets: the behavioural filter does not apply)")
    ap.add_argument("--n-random", type=int, default=20)
    ap.add_argument("--rank", type=int, default=8, help="dimension of the random subspaces")
    ap.add_argument("--smoke", action="store_true", help="the runner's smoke rows (same caches as a --smoke run)")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--only-sae", action="append", default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    import torch
    from harness import tasks as T
    from harness import families as F
    from harness.config import ExpConfig
    from harness.conditions import row_mask
    from harness.model import stages as S
    from harness.run import Runner, select_cells

    cfg = ExpConfig.load(a.config)
    if a.only_sae:
        import dataclasses
        cfg = dataclasses.replace(cfg, cells=select_cells(cfg.cells, a.only_sae))
    prof = load_profile("dev" if a.tiny else a.profile)
    prof.apply_env()
    args = types.SimpleNamespace(tiny=a.tiny, smoke=a.smoke, dry_run=False, finalize_only=False, worker=None, config=a.config,
                                 allow_dirty=a.allow_dirty)
    R = Runner(cfg, prof, args)
    git = provenance.git_state()
    if git["dirty"] and not (a.allow_dirty or a.tiny):
        raise SystemExit("working tree is dirty: commit, or pass --allow-dirty")
    ident = {"exp": "PG", "config": cfg.exp_id, "config_hash": provenance.canonical_hash(cfg.to_dict()), "all_test": a.all_test,
             "n_random": a.n_random, "rank": a.rank, "tiny": a.tiny, "smoke": a.smoke}
    run_hash = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:12]
    run_dir = (REPO_ROOT / "tests" / "_tiny_runs" if a.tiny else prof.root("runs_root")) / "PG" / run_hash
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows_out = []
    for cell in cfg.cells:
        sid = R.sae_id(cell.layer, cell.sae)
        rows = R.rows[cell.task]
        if a.all_test:
            idx = [i for i, r in enumerate(rows) if r["split"] == "test"]
        else:
            _, fl = R.flags(cell.task)
            groups = F.expand(cell.task, cell.eval_families) if cell.eval_families else None
            sel = {f: T.select(rows, fl, "test", f, R.n_test, groups=groups, per_group=True) for f in cfg.filters}
            idx = sorted(set().union(*sel.values()), key=lambda i: (rows[i].get("family", "pilot"), rows[i]["rank"]))
        if len(idx) < 2:
            log.warning("%s L%d: %d usable test pairs: skipped", cell.task, cell.layer, len(idx))
            continue
        sp = S.load_spans(R.spans_entry(cell.task, cell.layer), rows, idx, R.sae_entry(cell.task, cell.layer, sid))
        dx, dxh = sp.x_A - sp.x_B, sp.xh_A - sp.xh_B
        last, ctx = row_mask(sp, "last")[:, 0] > 0, row_mask(sp, "ctx")[:, 0] > 0
        tot = float((dx.double() ** 2).sum())
        for name, m in (("all", torch.ones_like(last)), ("ctx", ctx), ("last", last)):
            st = gamma_stats(dx, dxh, m, a.n_random, a.rank, seed=cell.layer * 131 + 7)
            rows_out.append({"task": cell.task, "layer": cell.layer, "dict": sid.key, "group": name, "n_pairs": len(idx),
                             "n_rows": int(m.sum()), "dx_energy_share": float((dx[m].double() ** 2).sum()) / max(1e-30, tot),
                             "gamma_rand_k": a.rank, **st})
        log.info("%s L%d %s: gamma whole %.3f (random %d-d %.3f)", cell.task, cell.layer, sid.key,
                 rows_out[-3]["gamma_whole"], a.rank, rows_out[-3]["gamma_rand_mean"])
    with (run_dir / "gain_probe.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows_out)
    (run_dir / "manifest.json").write_text(json.dumps({
        "exp_id": "PG", "run_hash": run_hash, "status": "complete", "smoke": a.smoke, "tiny": a.tiny, "table": "gain_probe.csv",
        "config": {"name": "gain_probe", "identity": ident, "source_config": a.config}, "git": git, "packages": provenance.packages(),
        "model": R.spec.key(), "created": provenance.now(), "wall_time_s": round(time.time() - t0, 1)}, indent=1, default=str))
    log.info("PG %s -> %s (%d rows)", run_hash, run_dir, len(rows_out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
