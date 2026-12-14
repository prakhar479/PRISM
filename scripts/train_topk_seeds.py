#!/usr/bin/env python
"""Batch 10: TopK dictionaries trained FROM SCRATCH with several seeds, to measure how much capture varies between independently trained dictionaries of one recipe.

    python scripts/train_topk_seeds.py --layer 12 --width 16k --ks 40,80 --seeds 0,1,2 --prefix topkscr      # server
    python scripts/train_topk_seeds.py --tiny --layer 1 --ks 4 --seeds 0,1 --prefix t_topk --steps 3         # tests

The architecture comparison of batch 8 has one dictionary per cell, so 'matched-L0 architectures agree within 0.03' sits at the noise floor of unknown size. This script trains
len(ks) x len(seeds) TopK SAEs (Gao et al. style: unit-norm decoder rows, encoder initialised as the decoder transpose, b_dec = data mean, MSE loss, Adam with a linearly decaying
learning rate, no auxiliary loss) on the SAME residual activations at (layer, Gemma 2 2B) with different initialisations and different batch orders. Data: the generic fit set
(data/generic/pile10k_6000x128_skip100.json, ~0.74M positions) cached once on the CPU and cycled for --epochs passes; the held-out CE on the 100-window evaluation set is recorded
before and after. DEVIATION, stated in the paper: the SAEBench suite trains on far more tokens, so these dictionaries are weaker (higher FVU); the quantity of interest is the
spread of capture ACROSS seeds at fixed recipe, and the comparison with the suite's TopK at the same k is made at the level of capture AND fidelity.
Output: <cache_root>/trained_dicts/<prefix>_s<seed>_k<k>_L<layer>_<width>/{params.npz, info.json, complete.json} (configs use sae: {dict: "trained:<name>"}), plus a run record PD/<name>."""
import argparse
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
from train_dictionary import MODEL_REVISION, eval_ce, load_ids

log = logging.getLogger("harness")


def train_topk(X, n_latents: int, k: int, seed: int, steps: int, batch: int, lr: float, device, log_every: int = 200):
    """Train one TopK SAE on X [N, d] (CPU tensor, any float dtype); returns (Dictionary, stats). Pure function of (X, n_latents, k, seed, steps, batch, lr)."""
    import torch
    from harness import dicts as Dct
    N, d = X.shape
    g = torch.Generator().manual_seed(1000 + seed)
    W_dec = torch.randn(n_latents, d, generator=g)
    W_dec /= W_dec.norm(dim=1, keepdim=True)
    W_enc = W_dec.clone().to(device).requires_grad_(True)                       # [n, d], tied init
    W_dec = W_dec.to(device).requires_grad_(True)
    b_enc = torch.zeros(n_latents, device=device, requires_grad=True)
    b_dec = X[: min(N, 100_000)].float().mean(0).to(device).clone().requires_grad_(True)
    params = [W_enc, W_dec, b_enc, b_dec]
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.05, 1.0 - s / max(1, steps)))
    rng = np.random.default_rng(seed)
    var = float(X[: min(N, 100_000)].float().var(0).sum())
    order, pos, tail, t0 = rng.permutation(N), 0, [], time.time()
    for step in range(steps):
        if pos + batch > N:
            order, pos = rng.permutation(N), 0
        x = X[torch.from_numpy(order[pos:pos + batch])].to(device, torch.float32)
        pos += batch
        z = (x - b_dec) @ W_enc.T + b_enc
        post = torch.relu(z)
        v, i = torch.topk(post, min(k, n_latents), dim=-1)
        f = torch.zeros_like(post).scatter(-1, i, v)
        xh = f @ W_dec + b_dec
        mse = ((x - xh) ** 2).sum(-1).mean()
        opt.zero_grad()
        mse.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():                                                  # unit-norm decoder rows (the encoder row is rescaled with it: x_hat unchanged)
            nrm = W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8)
            W_dec.div_(nrm)
            W_enc.mul_(nrm)
            b_enc.mul_(nrm[:, 0])
        tail.append(float(mse))
        if step % log_every == 0 or step == steps - 1:
            log.info("topk k=%d seed=%d step %d/%d fvu %.4f (%.0fs)", k, seed, step + 1, steps, tail[-1] / var, time.time() - t0)
    We, c = W_enc.detach().cpu(), b_dec.detach().cpu()
    sae = Dct.Dictionary(We, (b_enc.detach().cpu() - We @ c), torch.zeros(n_latents), W_dec.detach().cpu(), c, f"{n_latents}", 0, kind="topk", k=int(k))
    return sae, {"fvu_train_tail": float(np.mean(tail[-50:]) / var), "steps": steps, "wall_s": round(time.time() - t0, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--width", default="16k")
    ap.add_argument("--ks", default="40,80")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--prefix", default="topkscr")
    ap.add_argument("--profile", default=os.environ.get("HL_PROFILE", "server"))
    ap.add_argument("--fit-set", default="generic/pile10k_6000x128_skip100.json")
    ap.add_argument("--eval-set", default="generic/pile10k_100x128.json")
    ap.add_argument("--epochs", type=float, default=15.0)
    ap.add_argument("--steps", type=int, default=None, help="cap on optimizer steps (tests)")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=4e-4)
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
    from harness.sae import parse_width
    from src.models import runtime

    root = (REPO_ROOT / "tests" / "_tiny_cache") if a.tiny else prof.root("cache_root")
    git = provenance.git_state()
    if git["dirty"] and not (a.allow_dirty or a.tiny):
        raise SystemExit("working tree is dirty: commit, or pass --allow-dirty")
    device = torch.device("cpu") if a.tiny else resolve_device(prof.device)
    set_threads(None)
    spec = ModelSpec(name="tiny", dtype="float32", tiny_vocab=512, tiny_layers=a.layer + 2) if a.tiny else ModelSpec(revision=MODEL_REVISION, dtype=prof.model_dtype)
    model = build_model(spec, device, offload_embed=False if a.tiny else prof.offload_embed)
    fit_ids, fit_meta = load_ids(a.fit_set)
    ev_ids, ev_meta = load_ids(a.eval_set)
    if a.tiny:
        fit_ids = [[min(t, 511) for t in r] for r in fit_ids[:16]]
        ev_ids = [[min(t, 511) for t in r] for r in ev_ids[:4]]
    skip = int(fit_meta["skip_positions"])
    d_model = model.cfg.d_model
    n_lat = 128 if a.tiny else parse_width(a.width)
    chunks = []
    for s in range(0, len(fit_ids), 8):                                         # one pass over the fit set: residual activations at the layer, cached on the CPU in half precision
        t = torch.tensor(fit_ids[s:s + 8], device=device)
        with torch.inference_mode():
            x = runtime.resid_at(model, t, a.layer)
        chunks.append(x[:, skip:].reshape(-1, d_model).to(torch.float16 if not a.tiny else torch.float32).cpu())
    X = torch.cat(chunks)
    log.info("cached %d activations (%s)", len(X), tuple(X.shape))
    steps = int(round(a.epochs * len(X) / a.batch))
    if a.steps:
        steps = min(steps, a.steps)
    rec_root = (REPO_ROOT / "tests" / "_tiny_runs") if a.tiny else prof.root("runs_root")
    for k in [int(v) for v in a.ks.split(",")]:
        for seed in [int(v) for v in a.seeds.split(",")]:
            name = f"{a.prefix}_s{seed}_k{k}_L{a.layer}_{a.width}"
            out = Dct.trained_dir(root, name)
            if (out / "complete.json").exists():
                log.info("%s already trained; skipped", name)
                continue
            out.mkdir(parents=True, exist_ok=True)
            from harness.device import empty_cache, is_oom
            batch = max(64, min(a.batch, len(X)) >> int(os.environ.get("HL_OOM_LEVEL", "0")))      # the queue's OOM retries start smaller
            while True:
                try:
                    sae, st = train_topk(X, n_lat, k, seed, int(steps * min(a.batch, len(X)) / batch), batch, a.lr, device)   # same number of samples seen
                    break
                except Exception as e:  # noqa: BLE001 - accelerator OOM only: halve the batch and train this dictionary again
                    if not is_oom(e) or batch <= 64:
                        raise
                    empty_cache()
                    batch //= 2
                    log.warning("%s: out of memory: batch -> %d", name, batch)
            sae.layer, sae.width = a.layer, a.width
            sae.to_device(device)
            after = eval_ce(model, runtime, sae, a.layer, ev_ids, skip, device)
            log.info("%s after: %s", name, after)
            Dct.save_npz_dict(out / "params.npz", sae)
            info = {"name": name, "mode": "topk_scratch", "layer": a.layer, "width": a.width, "kind": "topk", "k": k, "seed": seed, "lr": a.lr, "batch": batch,
                    "epochs": a.epochs, "fit_set": {"file": a.fit_set, "hash": fit_meta["hash"]}, "eval_set": {"file": a.eval_set, "hash": ev_meta["hash"]},
                    "eval_after": after, **st, "git": git, "model": spec.key(), "tiny": a.tiny, "created": provenance.now()}
            import hashlib
            sha = hashlib.sha256((out / "params.npz").read_bytes()).hexdigest()
            info["params_sha256"] = sha
            (out / "info.json").write_text(json.dumps(info, indent=1, default=str))
            (out / "complete.json").write_text(json.dumps({"name": name, "created": provenance.now(), "params_sha256": sha}))
            rec = rec_root / "PD" / name
            rec.mkdir(parents=True, exist_ok=True)
            (rec / "info.json").write_text(json.dumps(info, indent=1, default=str))
            (rec / "manifest.json").write_text(json.dumps({"exp_id": "PD", "run_hash": name, "status": "complete", "smoke": False, "tiny": a.tiny,
                                                           "config": {"name": "trained_dictionary", "args": vars(a)}, "git": git, "created": provenance.now(),
                                                           "packages": provenance.packages()}, indent=1, default=str))
            log.info("%s -> %s", name, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
