"""Trained steering direction (batch 11). The mean-difference steering vector of E10 moves the answer on one task of four; this fits the DIRECTION inside the task subspace U that moves it
best, on the TRAIN pairs only, so that "steering through the dictionary" is tested with a vector that works. The vector keeps the norm-matched form of steer(): at every patched row it adds
scale x |m_row| x v with v = U a / |a| a unit vector in span(U) (m_row = the train mean difference of that row); only the 8 coefficients a are trained (model frozen), by cross-entropy toward A's answer on the
run on B, initialised at the projected mean difference (so training can only improve on E10's vector on the train pairs)."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch import nn

from src.models import runtime


def fit_steer_dir(model, layer: int, rows: Sequence[dict], train_idx: Sequence[int], spans, U: torch.Tensor, row_norms: torch.Tensor, m_mean: torch.Tensor,
                  epochs: int = 3, lr: float = 0.05, seed: int = 0, step_tokens: int = 1024, device="cpu"):
    """spans: Spans of train_idx (same order); U [d, k]; row_norms [n_rows, 1] = |m_row| for every span row; m_mean [d] = mean of the train mean-difference rows (initialisation).
    Returns (a_unit [k] float32 numpy, info); the steering direction is U @ a_unit."""
    U = U.float().to(device)
    k = U.shape[1]
    a0 = (m_mean.float().to(device) @ U)
    if float(a0.norm()) < 1e-8:
        g = torch.Generator().manual_seed(seed)
        a0 = torch.randn(k, generator=g).to(device)
    xB = spans.x_B.clone().float()
    norms = row_norms.float()
    with torch.inference_mode(False), torch.enable_grad():
        a = nn.Parameter((a0 / a0.norm()).clone())
        opt = torch.optim.Adam([a], lr=lr)
        pre = []
        with torch.no_grad():
            for q, i in enumerate(train_idx):
                r = rows[i]
                tB = torch.tensor([r["corrupt_ids"]], device=device)
                R0 = runtime.resid_at(model, tB, layer)
                pre.append({"T": int(r["T"]), "fd": int(r["first_diff"]), "R0": R0[0].cpu(), "tB": tB[0].cpu(), "a": int(r["ans_A"]), "b": int(r["ans_B"]), "sl": spans.rows(q)})
        rng = np.random.default_rng(seed + 29)

        def batches():
            by_T = {}
            for p in range(len(pre)):
                by_T.setdefault(pre[p]["T"], []).append(p)
            out = []
            for T, ps in by_T.items():
                per = max(1, int(step_tokens) // max(1, T))
                ps = [ps[j] for j in rng.permutation(len(ps))]
                out += [ps[j:j + per] for j in range(0, len(ps), per)]
            return [out[j] for j in rng.permutation(len(out))]

        def forward(ps, grad: bool):
            T = pre[ps[0]]["T"]
            R0 = torch.stack([pre[p]["R0"] for p in ps]).to(device)
            tB = torch.stack([pre[p]["tB"] for p in ps]).to(device)
            v = U @ (a / a.norm())
            x = R0.clone()
            for j, p in enumerate(ps):
                e = pre[p]
                x[j, e["fd"]:T] = (xB[e["sl"]].to(device) + norms[e["sl"]].to(device) * v[None, :]).to(x.dtype)
            with torch.set_grad_enabled(grad):
                return runtime.last_logits_from(model, x, layer, tB)

        def loss_of(lg, ps):
            tgt = torch.tensor([pre[p]["a"] for p in ps], device=lg.device)
            return nn.functional.cross_entropy(lg.float(), tgt)

        def step(ps):
            nonlocal step_tokens
            try:
                loss = loss_of(forward(ps, True), ps)
                opt.zero_grad()
                loss.backward()
                opt.step()
                return float(loss.detach()) * len(ps)
            except Exception as e:  # noqa: BLE001 - re-raised unless it is an OOM we can back off from
                from harness.device import is_oom
                if not is_oom(e) or len(ps) == 1:
                    raise
            from harness.device import empty_cache
            opt.zero_grad()
            empty_cache()
            step_tokens = max(1, step_tokens // 2)
            h = len(ps) // 2
            return step(ps[:h]) + step(ps[h:])

        def mean_margin():
            with torch.no_grad():
                d = []
                for p in range(len(pre)):
                    lg = forward([p], False)[0]
                    d.append(float(lg[pre[p]["a"]] - lg[pre[p]["b"]]))
            return float(np.mean(d))

        margin0 = mean_margin()
        losses = []
        for ep in range(epochs):
            tot = 0.0
            for ps in batches():
                tot += step(ps)
            losses.append(tot / max(1, len(pre)))
        margin1 = mean_margin()
        au = (a / a.norm()).detach().float().cpu().numpy()
    info = {"k": int(k), "epochs": epochs, "lr": lr, "seed": seed, "n_train": len(pre), "losses": losses, "train_margin_init": margin0, "train_margin_fit": margin1,
            "cos_to_init": float(np.dot(au, (a0 / a0.norm()).cpu().numpy()))}
    return au.astype(np.float32), info
