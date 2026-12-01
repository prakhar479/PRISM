#!/usr/bin/env python
"""Batch 3: a dictionary-INDEPENDENT baseline for the depth atlas: the rank-r PCA reconstruction of the residual stream, as a trained dictionary.

    python scripts/fit_pca_dict.py --model gemma-3-1b-pt --revision <sha> --layers 7 13 15 17 22 --ranks 64 256 \\
        --generic generic/pile10k_6000x128_skip100_g3.json --prefix pca_g3
    python scripts/fit_pca_dict.py --tiny --layers 1 --ranks 8 16 --prefix pca_tiny

xhat = mean + (x - mean) U U^T with U the top-r principal directions of the residual stream at `layer` on generic text (first
2000 documents of the fit set; positions >= skip). It is not sparse and has no learned encoder: if capture along a task subspace shows the
same depth pattern for a PCA reconstruction of equal FVU as for Gemma Scope SAEs, the pattern belongs to the residual stream's geometry
and not to sparse dictionaries (the review's 'dictionary-independent baseline'). Stored like any trained dictionary: configs use
`sae: {dict: "trained:<prefix>_L<layer>_r<rank>", width: 16k}`; the container is a JumpReLU with threshold -1e30 (f = z exactly), W_enc = W_dec^T = U^T,
b_enc = -mean U, b_dec = mean. Finished dictionaries are skipped. Output: <cache_root>/trained_dicts/<name>/{params.npz, info.json, complete.json}."""
import argparse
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

log = logging.getLogger("harness")
WINDOWS = 2000


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gemma-2-2b")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--layers", type=int, nargs="+", required=True)
    ap.add_argument("--ranks", type=int, nargs="+", required=True)
    ap.add_argument("--generic", default="generic/pile10k_6000x128_skip100.json")
    ap.add_argument("--prefix", required=True, help="dictionary names: <prefix>_L<layer>_r<rank>")
    ap.add_argument("--profile", default=os.environ.get("HL_PROFILE", "server"))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--windows", type=int, default=WINDOWS, help="generic documents used (smoke tests: a few)")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    prof = load_profile("dev" if a.tiny else a.profile)
    prof.apply_env()
    import torch
    from harness import dicts as Dct
    from harness.device import resolve_device, set_threads
    from harness.model import ModelSpec, build_model
    from src.models import runtime

    root = (REPO_ROOT / "tests" / "_tiny_cache") if a.tiny else prof.root("cache_root")
    names = {(L, r): f"{a.prefix}_L{L}_r{r}" for L in a.layers for r in a.ranks}
    todo = {k: n for k, n in names.items() if not (Dct.trained_dir(root, n) / "complete.json").exists()}
    if not todo:
        log.info("all %d PCA dictionaries already fitted", len(names))
        return 0
    git = provenance.git_state()
    if git["dirty"] and not (a.allow_dirty or a.tiny):
        raise SystemExit("working tree is dirty: commit, or pass --allow-dirty")
    g = json.loads((REPO_ROOT / "data" / a.generic).read_text())
    skip = int(g["skip_positions"])
    device = torch.device("cpu") if a.tiny else resolve_device(prof.device)
    set_threads(None)
    if a.tiny:
        vocab = 256_000 if a.model == "gemma-2-2b" else 262_208
        spec = ModelSpec(name="tiny", dtype="float32", tiny_vocab=vocab, tiny_layers=max(a.layers) + 2)
        ids = [[min(t, vocab - 1) for t in r] for r in g["ids"][:16]]
    else:
        if not a.revision:
            raise SystemExit("--revision is required for a real model")
        spec = ModelSpec(name=a.model, revision=a.revision, dtype=prof.model_dtype)
        ids = g["ids"][:a.windows]
    model = build_model(spec, device, offload_embed=False if a.tiny else prof.offload_embed)
    d = int(model.cfg.d_model)
    layers = sorted({L for L, _ in todo})
    S = {L: torch.zeros(d, d, dtype=torch.float64, device=device) for L in layers}
    sx = {L: torch.zeros(d, dtype=torch.float64, device=device) for L in layers}
    n = 0
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(ids), a.batch):
            t = torch.tensor([list(r) for r in ids[i:i + a.batch]], device=device)
            hooks, got = [], {}
            for L in layers:
                def fn(act, hook, L=L):
                    got[L] = act[:, skip:].detach().float().reshape(-1, d)
                    return None
                from harness.model import hook_name
                hooks.append((hook_name(L), fn))
            runtime.final_resid(model, t, hooks)
            for L in layers:
                x = got[L].double()
                S[L] += x.T @ x
                sx[L] += x.sum(0)
            n += len(got[layers[0]])
    log.info("PCA statistics from %d rows (%.0fs)", n, time.time() - t0)
    for L in layers:
        mean = sx[L] / n
        cov = (S[L] / n - torch.outer(mean, mean)).cpu()
        ev, V = torch.linalg.eigh(cov)
        order = torch.argsort(ev, descending=True)
        ev, V = ev[order], V[:, order]
        total = float(ev.clamp_min(0).sum())
        for (L2, r), name in todo.items():
            if L2 != L:
                continue
            U = V[:, :r].float()
            m32 = mean.float().cpu()
            sae = Dct.Dictionary(U.T.contiguous(), -(m32 @ U), torch.full((r,), -1e30), U.T.contiguous(), m32, "16k", L, kind="jumprelu")
            out = Dct.trained_dir(root, name)
            out.mkdir(parents=True, exist_ok=True)
            Dct.save_npz_dict(out / "params.npz", sae)
            sha = hashlib.sha256((out / "params.npz").read_bytes()).hexdigest()
            info = {"name": name, "mode": "pca", "layer": L, "rank": r, "explained_variance_share": float(ev[:r].clamp_min(0).sum()) / total,
                    "fvu_generic": 1.0 - float(ev[:r].clamp_min(0).sum()) / total, "n_rows": n, "generic": {"file": a.generic, "hash": g["hash"]},
                    "windows": len(ids), "git": git, "model": spec.key(), "tiny": a.tiny, "created": provenance.now(), "params_sha256": sha}
            (out / "info.json").write_text(json.dumps(info, indent=1, default=str))
            (out / "complete.json").write_text(json.dumps({"name": name, "created": provenance.now(), "params_sha256": sha}))
            log.info("%s: rank %d explains %.3f of the variance (FVU %.3f)", name, r, info["explained_variance_share"], info["fvu_generic"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
