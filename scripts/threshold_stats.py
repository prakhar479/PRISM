#!/usr/bin/env python
"""Label-free, per-(layer, dictionary) threshold statistics on GENERIC text (batch 7; a candidate label-free locator of where a dictionary will under-capture).

    python scripts/threshold_stats.py --config configs/batch7/P70.yaml [--smoke] [--tiny]

For every distinct (layer, dictionary) of the config's cells, over the cached generic residual rows that add-ons are fitted on (<= ADDON_MAX_ROWS rows), with z = x W_enc + b_enc and thresholds theta:
  l0               mean number of active latents (z > theta) per row
  sub_pos          mean number of latents with 0 < z <= theta per row (the dead zone's positive part)
  sub_ratio        sub_pos / l0
  q50 / q90        median / 90th percentile of z / theta among the sub-threshold positive entries
  near_frac        fraction of sub-threshold positive entries with z > 0.5 theta (close to switching on)
  sub_mass         sum of z over sub-threshold positives / sum of z over active entries (mass hidden below the threshold relative to mass kept)
  sub_energy       |sum_{0<z<=theta} z d_i|^2 / |sum_{z>theta} z d_i|^2  (energy of the hidden decode relative to the kept decode; d_i decoder rows)
  jump_mean        mean theta / sigma(z) over latents (threshold height in units of the latent's own spread)
  mirror           mean number of latents with -theta <= z < 0 per row (the density of the mirror-band control mslin); mirror_ratio = mirror / sub_pos
  alpha_iso        scalar ridge alpha of the error on x (the `iso` add-on);  alpha_isot = tr(W_lin)/d (the `isot` add-on: lin's mean gain). capture(iso arm) = capture(base) + alpha exactly, so
                   alpha_isot is a LABEL-FREE per-layer estimate of the along-U shortfall that an isotropic un-shrink removes (candidate locator, tested against the atlas)
Needs the generic caches of the run (stage 1) on the node; no task data, no labels. Output: <runs_root>/TS/<hash>/threshold_stats.csv + manifest."""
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
FIELDS = ["layer", "dict", "n_rows", "l0", "sub_pos", "sub_ratio", "q50", "q90", "near_frac", "sub_mass", "sub_energy", "jump_mean", "mean_z_active", "mean_z_sub", "mirror", "mirror_ratio", "kurt_med", "skew_med", "gauss_sub_ratio", "gauss_act_ratio", "alpha_iso", "alpha_isot"]


def stats_for(base, chunks, device):
    """Streaming statistics of one dictionary over generic residual chunks. Pure function of (base, chunks): the unit-tested core."""
    import torch
    We, be, th, Wd = (base.W_enc_T.to(device).float(), base.b_enc.to(device).float(), base.threshold.to(device).float(), base.W_dec.to(device).float())
    n = n_act = n_sub = n_near = n_mir = 0
    sz_act = sz_sub = 0.0
    e_hid = e_kept = 0.0
    ratios = []
    zs = zs2 = zs3 = zs4 = None
    for X in chunks:
        x = X.reshape(-1, X.shape[-1]).float().to(device)
        for a in range(0, len(x), 2048):
            z = x[a:a + 2048] @ We.T + be
            act = z > th
            sub = (z > 0) & ~act
            n += len(z)
            n_act += int(act.sum())
            n_sub += int(sub.sum())
            n_mir += int(((z < 0) & (z >= -th)).sum())
            sz_act += float((z * act).sum())
            sz_sub += float((z * sub).sum())
            r = (z / th.clamp_min(1e-8))[sub]
            n_near += int((r > 0.5).sum())
            if len(ratios) < 40 and len(r):
                ratios.append(r[:200000].cpu().numpy())
            hid, kept = (z * sub) @ Wd, (z * act) @ Wd
            e_hid += float((hid ** 2).sum())
            e_kept += float((kept ** 2).sum())
            zs = z.sum(0).double() if zs is None else zs + z.sum(0).double()
            zs2 = (z.double() ** 2).sum(0) if zs2 is None else zs2 + (z.double() ** 2).sum(0)
            zs3 = (z.double() ** 3).sum(0) if zs3 is None else zs3 + (z.double() ** 3).sum(0)
            zs4 = (z.double() ** 4).sum(0) if zs4 is None else zs4 + (z.double() ** 4).sum(0)
    r = np.concatenate(ratios) if ratios else np.array([np.nan])
    sig = (zs2 / n - (zs / n) ** 2).clamp_min(1e-12).sqrt().float()
    # Gaussianity of the pre-activations (reviewer request): per-latent skew / excess kurtosis from raw moments, and the observed counts of
    # active / sub-threshold entries against the counts a per-latent Gaussian N(mean, var) would give (ratio > 1: heavier tails than Gaussian).
    m1, m2, m3, m4 = zs / n, zs2 / n, zs3 / n, zs4 / n
    var = (m2 - m1 ** 2).clamp_min(1e-12)
    skew = (m3 - 3 * m1 * m2 + 2 * m1 ** 3) / var ** 1.5
    kurt = (m4 - 4 * m1 * m3 + 6 * m1 ** 2 * m2 - 3 * m1 ** 4) / var ** 2 - 3
    thd, sd = th.double(), var.sqrt()
    cdf = lambda t: 0.5 * (1 + torch.erf((t - m1) / (sd * 2 ** 0.5)))
    pred_act = float((1 - cdf(thd)).sum())
    pred_sub = float((cdf(thd) - cdf(torch.zeros_like(thd))).sum())
    return {"n_rows": n, "l0": n_act / n, "sub_pos": n_sub / n, "sub_ratio": n_sub / max(1, n_act), "q50": float(np.median(r)), "q90": float(np.quantile(r, 0.9)),
            "near_frac": n_near / max(1, n_sub), "sub_mass": sz_sub / max(1e-30, sz_act), "sub_energy": e_hid / max(1e-30, e_kept),
            "mirror": n_mir / n, "mirror_ratio": n_mir / max(1, n_sub), "kurt_med": float(kurt.median()), "skew_med": float(skew.median()), "gauss_sub_ratio": (n_sub / n) / max(1e-12, pred_sub), "gauss_act_ratio": (n_act / n) / max(1e-12, pred_act), "jump_mean": float((th / sig).mean()), "mean_z_active": sz_act / max(1, n_act), "mean_z_sub": sz_sub / max(1, n_sub)}


def runner_args(a):
    """CPU job (queue `gpu: none`): cpu_only keeps the Runner off the profile's CUDA device (batch-7 box: 'profile asks for cuda but CUDA is not available')."""
    return types.SimpleNamespace(tiny=a.tiny, smoke=a.smoke, dry_run=False, finalize_only=False, cpu_only=True, worker=None, config=a.config, allow_dirty=a.allow_dirty)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--profile", default=os.environ.get("HL_PROFILE", "server"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-alpha", action="store_true", help="skip the iso / isot scalar fits (two d x d moment passes per dictionary)")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--only-sae", action="append", default=None)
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
    args = runner_args(a)
    R = Runner(cfg, prof, args)
    git = provenance.git_state()
    if git["dirty"] and not (a.allow_dirty or a.tiny):
        raise SystemExit("working tree is dirty: commit, or pass --allow-dirty")
    ident = {"exp": "TS", "config": cfg.exp_id, "config_hash": provenance.canonical_hash(cfg.to_dict()), "tiny": a.tiny, "smoke": a.smoke}
    run_hash = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:12]
    run_dir = (REPO_ROOT / "tests" / "_tiny_runs" if a.tiny else prof.root("runs_root")) / "TS" / run_hash
    run_dir.mkdir(parents=True, exist_ok=True)
    from harness import dicts as Dct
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
        chunks = R._capped_shards(r_, Dct.ADDON_MAX_ROWS)
        dev = R.device if not a.tiny else torch.device("cpu")
        st = stats_for(base, chunks, dev)
        if not a.no_alpha:                                   # the isotropic arms' scalars (fitted exactly as the add-ons: generic rows, lin's regularisation)
            mk = lambda: R._capped_shards(r_, Dct.ADDON_MAX_ROWS)
            st["alpha_iso"] = float(Dct.fit_addon_safe(base, mk, "iso", device=dev)["info"]["alpha"])
            st["alpha_isot"] = float(Dct.fit_addon_safe(base, mk, "isot", device=dev)["info"]["alpha"])
        rows.append({"layer": sid.layer, "dict": sid.key, **st})
        log.info("%s: l0 %.1f sub_pos %.1f sub_ratio %.2f near_frac %.2f sub_energy %.2f", sid.key, st["l0"], st["sub_pos"], st["sub_ratio"], st["near_frac"], st["sub_energy"])
    with (run_dir / "threshold_stats.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (run_dir / "manifest.json").write_text(json.dumps({"exp_id": "TS", "run_hash": run_hash, "status": "complete", "smoke": a.smoke, "tiny": a.tiny, "table": "threshold_stats.csv",
                                                       "config": {"name": "threshold_stats", "identity": ident, "source_config": a.config}, "git": git, "packages": provenance.packages(),
                                                       "created": provenance.now(), "wall_time_s": round(time.time() - t0, 1)}, indent=1, default=str))
    log.info("TS %s -> %s (%d dictionaries)", run_hash, run_dir, len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
