"""E12: how well one SAE reconstructs ordinary text of one language/script (handoff 7.10).

Per (token-window set, layer, SAE) it measures, over positions >= skip of every window (BOS / attention sinks untouched):
  CE clean / spliced (x -> x_hat) / mean-ablated / zero-ablated, and
  CE loss recovered = (CE_ablate - CE_splice) / (CE_ablate - CE_clean), for both ablations (the pilot reported the mean one),
  FVU = sum |x - x_hat|^2 / sum |x - mean|^2, |eps|/|x| (mean of per-position ratios), L0 (active latents per position).
Everything is kept per window so that confidence intervals come from a bootstrap over windows (the unit of resampling),
not over tokens. The mean residual is taken over the same set (as the pilot did); pass 1 collects it, pass 2 splices.
The math is in pure functions (`recovered`, `summarize`) tested without a model; `measure` drives the model.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch

from harness.model import hook_name
from harness.sae import decompose


def recovered(ce_clean, ce_splice, ce_ablate):
    """(CE_ablate - CE_splice) / (CE_ablate - CE_clean); nan when ablation costs nothing."""
    d = ce_ablate - ce_clean
    return float("nan") if abs(d) < 1e-9 else (ce_ablate - ce_splice) / d


def summarize(per_doc: Dict[str, np.ndarray], n_scored: int, n_boot: int = 2000, seed: int = 0) -> dict:
    """Point estimates and 95% bootstrap CIs over windows. `per_doc` has, per window: nll_clean / nll_splice / nll_mean /
    nll_zero (summed NLL over scored predictions), pred (number of scored predictions), fvu_num, fvu_den, eps_ratio_sum,
    l0_sum, pos (positions)."""
    n = len(per_doc["pred"])
    def stats(ix):
        p = per_doc["pred"][ix].sum()
        c, s, m, z = (per_doc[k][ix].sum() / p for k in ("nll_clean", "nll_splice", "nll_mean", "nll_zero"))
        pos = per_doc["pos"][ix].sum()
        return {"ce_clean": c, "ce_splice": s, "ce_mean_ablate": m, "ce_zero_ablate": z,
                "recovered_mean": recovered(c, s, m), "recovered_zero": recovered(c, s, z),
                "ce_delta": s - c,
                "fvu": per_doc["fvu_num"][ix].sum() / per_doc["fvu_den"][ix].sum(),
                "eps_over_x": per_doc["eps_ratio_sum"][ix].sum() / pos, "l0": per_doc["l0_sum"][ix].sum() / pos,
                **({"ce_noise": per_doc["nll_noise"][ix].sum() / p, "ce_perturb": per_doc["nll_perturb"][ix].sum() / p,
                    "noise_delta": (per_doc["nll_noise"][ix].sum() - per_doc["nll_clean"][ix].sum()) / p,
                    "perturb_delta": (per_doc["nll_perturb"][ix].sum() - per_doc["nll_clean"][ix].sum()) / p,
                    "splice_over_noise": (s - c) / ((per_doc["nll_noise"][ix].sum() / p) - c)
                    if abs((per_doc["nll_noise"][ix].sum() / p) - c) > 1e-12 else float("nan")}
                   if "nll_noise" in per_doc else {}),
                **({"shuffle_delta": (per_doc["nll_shuffle"][ix].sum() - per_doc["nll_clean"][ix].sum()) / p,
                    "perturb_half_delta": (per_doc["nll_perturb_half"][ix].sum() - per_doc["nll_clean"][ix].sum()) / p,
                    "perturb_double_delta": (per_doc["nll_perturb_double"][ix].sum() - per_doc["nll_clean"][ix].sum()) / p,
                    # splice cost / cost of random noise ALONE (x + eta) at equal norm: Gurnee's comparison (> 1: the error is worse than noise).
                    # NOT splice_over_noise, which divides by the cost of splice PLUS noise and is < 1 by construction.
                    "splice_over_perturb": (s - c) / ((per_doc["nll_perturb"][ix].sum() - per_doc["nll_clean"][ix].sum()) / p)
                    if abs(per_doc["nll_perturb"][ix].sum() - per_doc["nll_clean"][ix].sum()) > 1e-12 else float("nan"),
                    "splice_over_shuffle": (s - c) / ((per_doc["nll_shuffle"][ix].sum() - per_doc["nll_clean"][ix].sum()) / p)
                    if abs(per_doc["nll_shuffle"][ix].sum() - per_doc["nll_clean"][ix].sum()) > 1e-12 else float("nan")}
                   if "nll_shuffle" in per_doc else {})}
    point = stats(np.arange(n))
    rng = np.random.default_rng(seed)
    boots = [stats(rng.integers(0, n, n)) for _ in range(n_boot)]
    out = {"n_windows": n, "n_tokens": int(n_scored)}
    for k, v in point.items():
        arr = np.array([b[k] for b in boots], dtype=float)
        out[k] = float(v)
        out[k + "_lo"], out[k + "_hi"] = (float(np.nanpercentile(arr, 2.5)), float(np.nanpercentile(arr, 97.5))) if not np.all(np.isnan(arr)) else (float("nan"),) * 2
    return out


def to_device(sae, device):
    if hasattr(sae, "base") or getattr(sae, "kind", "jumprelu") != "jumprelu":     # harness/dicts.py wrappers and kinds
        return sae.to_device(device)
    for a in ("W_enc_T", "b_enc", "threshold", "W_dec", "b_dec"):
        setattr(sae, a, getattr(sae, a).to(device))
    return sae


def _tok_nll(model, runtime, tokens: torch.Tensor, hooks, skip: int) -> torch.Tensor:
    """Per-prediction NLL [B, L-1-skip] (float64, CPU) for predictions at positions skip..L-2 (logits in position chunks)."""
    R = runtime.final_resid(model, tokens, hooks)
    B, L = tokens.shape
    step = max(1, runtime.LOGIT_CHUNK_BYTES // (B * model.cfg.d_vocab * 4 * 2))
    out = torch.zeros(B, L - 1 - skip, dtype=torch.float64)
    for a in range(skip, L - 1, step):
        b = min(a + step, L - 1)
        lp = torch.log_softmax(runtime.head(model, R[:, a:b]), -1)
        out[:, a - skip:b - skip] = -lp.gather(-1, tokens[:, a + 1:b + 1, None].to(lp.device))[..., 0].double().cpu()
    return out


def _doc_nll(model, runtime, tokens: torch.Tensor, hooks, skip: int) -> torch.Tensor:
    """Summed NLL per row over predictions at positions skip..L-2."""
    return _tok_nll(model, runtime, tokens, hooks, skip).sum(1)


def norm_matched_noise(eps: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Isotropic Gaussian directions scaled to each row's |eps| (same per-token error size, random direction)."""
    eta = torch.randn(eps.shape, generator=gen, device=eps.device, dtype=torch.float32)
    return eta * (eps.norm(dim=-1, keepdim=True) / eta.norm(dim=-1, keepdim=True).clamp_min(1e-12))


@torch.inference_mode()
def measure(model, sae, layer: int, ids: Sequence[Sequence[int]], skip: int, budget, device, log=print,
            extras: bool = False, tokens: bool = False, seed: int = 0, protocol: bool = False) -> Dict[str, np.ndarray]:
    """Per-window arrays described in `summarize` for one SAE at one layer.

    extras (E23, exploratory 2026-11-18): two norm-matched controls per window, to separate "how big the SAE error is" from
    "which direction it points": nll_noise = splice x_hat + eta and nll_perturb = x + eta, eta isotropic with |eta| = |eps|
    per token (fixed seed per batch). tokens: also per-prediction NLLs (key tok_<name>, float32 [N, T-1-skip]) for clean and
    splice (and the extras), for token-level analyses."""
    from src.models import runtime
    from harness.device import empty_cache, is_oom
    docs = [list(r) for r in ids]
    T = len(docs[0])
    hn = hook_name(layer)
    sae = to_device(sae, device)
    d = int(sae.b_dec.shape[0])

    def loop(fn):
        a = 0
        while a < len(docs):
            n = budget.rows_for(T)
            t = torch.tensor(docs[a:a + n], dtype=torch.long, device=device)
            try:
                fn(a, t)
            except Exception as e:  # noqa: BLE001
                if is_oom(e) and budget.shrink():
                    empty_cache()
                    continue
                raise
            a += len(t)

    N = len(docs)
    z = lambda: np.zeros(N)
    out = {k: z() for k in ("nll_clean", "nll_splice", "nll_mean", "nll_zero", "pred", "fvu_num", "fvu_den", "eps_ratio_sum", "l0_sum", "pos")}
    if extras:
        out.update({k: z() for k in ("nll_noise", "nll_perturb")})
    if protocol:                                   # batch 3: the controls that settle 'is the error worse than noise?' (see summarize)
        out.update({k: z() for k in ("nll_shuffle", "nll_perturb_half", "nll_perturb_double")})
    tok_names = (["clean", "splice"] + (["noise", "perturb"] if extras else [])) if tokens else []
    for k in tok_names:
        out["tok_" + k] = np.zeros((N, T - 1 - skip), dtype=np.float32)
    pred = (T - 1 - skip)
    out["pred"][:] = pred
    out["pos"][:] = T - skip
    s1 = torch.zeros(d, dtype=torch.float64)

    # pass 1: clean NLL and the mean residual
    def p1(a, t):
        acc = {}
        def grab(act, hook):
            acc["x"] = act[:, skip:].detach().double().sum((0, 1)).cpu()
        tn = _tok_nll(model, runtime, t, [(hn, grab)], skip)
        out["nll_clean"][a:a + len(t)] = tn.sum(1).numpy()
        if tokens:
            out["tok_clean"][a:a + len(t)] = tn.numpy()
        nonlocal s1
        s1 += acc["x"]
    loop(p1)
    mean = (s1 / (N * (T - skip))).float()
    mean_d = mean.to(device)

    # pass 2: spliced / mean-ablated / zero-ablated NLL and the reconstruction statistics
    def p2(a, t):
        B = len(t)
        st = {}
        def splice(act, hook):
            act = act.clone()
            x = act[:, skip:]
            xh, eps, l0 = decompose(sae, x.reshape(-1, x.shape[-1]), device=device)
            x32 = x.float().reshape(-1, x.shape[-1])
            sh = (B, T - skip)
            st["num"] = (eps ** 2).sum(-1).reshape(sh).double().sum(1).cpu()
            st["den"] = ((x32 - mean_d) ** 2).sum(-1).reshape(sh).double().sum(1).cpu()
            st["ratio"] = (eps.norm(dim=-1) / x32.norm(dim=-1).clamp_min(1e-12)).reshape(sh).double().sum(1).cpu()
            st["l0"] = l0.reshape(sh).double().sum(1).cpu()
            act[:, skip:] = xh.reshape(x.shape).to(act.device, act.dtype)
            return act
        def ablate(val):
            def f(act, hook):
                act = act.clone()
                act[:, skip:] = val.to(act.device, act.dtype)
                return act
            return f
        zero = torch.zeros_like(mean_d)
        sl = slice(a, a + B)
        ts = _tok_nll(model, runtime, t, [(hn, splice)], skip)
        out["nll_splice"][sl] = ts.sum(1).numpy()
        if tokens:
            out["tok_splice"][sl] = ts.numpy()
        if extras:
            def noisy(base):
                def f(act, hook):
                    act = act.clone()
                    x = act[:, skip:]
                    x2 = x.reshape(-1, x.shape[-1])
                    xh, eps, _ = decompose(sae, x2, device=device)
                    gen = torch.Generator(device=eps.device).manual_seed(seed * 1_000_003 + a)
                    eta = norm_matched_noise(eps, gen)
                    new = (xh if base == "xhat" else x2.float()) + eta
                    act[:, skip:] = new.reshape(x.shape).to(act.device, act.dtype)
                    return act
                return f
            for name, base in (("noise", "xhat"), ("perturb", "x")):
                tx = _tok_nll(model, runtime, t, [(hn, noisy(base))], skip)
                out["nll_" + name][sl] = tx.sum(1).numpy()
                if tokens:
                    out["tok_" + name][sl] = tx.numpy()
        if protocol:
            def variant(kind):
                def f(act, hook):
                    act = act.clone()
                    x = act[:, skip:]
                    x2 = x.reshape(-1, x.shape[-1])
                    xh, eps, _ = decompose(sae, x2, device=device)
                    gen = torch.Generator(device=eps.device).manual_seed(seed * 1_000_003 + a + 17)
                    if kind == "shuffle":          # each token keeps its reconstruction and gets ANOTHER token's error: same norms, wrong direction content
                        new = xh + eps[torch.randperm(len(eps), generator=gen, device=eps.device)]
                    else:                          # x + c * eta: random noise alone at 0.5x / 2x the error's norm (the dose-response)
                        c = {"perturb_half": 0.5, "perturb_double": 2.0}[kind]
                        new = x2.float() + c * norm_matched_noise(eps, gen)
                    act[:, skip:] = new.reshape(x.shape).to(act.device, act.dtype)
                    return act
                return f
            for kind in ("shuffle", "perturb_half", "perturb_double"):
                out["nll_" + kind][sl] = _tok_nll(model, runtime, t, [(hn, variant(kind))], skip).sum(1).numpy()
        out["nll_mean"][sl] = _doc_nll(model, runtime, t, [(hn, ablate(mean_d))], skip).numpy()
        out["nll_zero"][sl] = _doc_nll(model, runtime, t, [(hn, ablate(zero))], skip).numpy()
        out["fvu_num"][sl], out["fvu_den"][sl] = st["num"].numpy(), st["den"].numpy()
        out["eps_ratio_sum"][sl], out["l0_sum"][sl] = st["ratio"].numpy(), st["l0"].numpy()
    loop(p2)
    return out


DIFF_FIELDS = ["gamma_generic", "reldiff_generic", "gamma_generic_rand", "gamma_generic_near", "gamma_generic_far", "n_diff_rows"]


@torch.inference_mode()
def diff_fidelity(model, sae, layer: int, ids: Sequence[Sequence[int]], skip: int, budget, device, n_pairs: int = 256, seed: int = 0,
                  n_random: int = 10, rank: int = 8) -> Dict[str, float]:
    """Difference fidelity on held-out GENERIC text: the gain of the reconstruction on the difference between two nearly identical windows.

    For each of `n_pairs` windows one token (position p in [skip - 40, T - 3]) is replaced by another token of the same window; with x, x' the residual
    streams and x_hat, x_hat' their reconstructions, over the positions >= max(p, skip):
        gamma_generic  = sum <dx_hat, dx> / sum <dx, dx>            (1 = the reconstruction carries differences at full size)
        reldiff_generic = sum |dx_hat - dx|^2 / sum |dx|^2
        gamma_generic_rand: gamma on random `rank`-dim subspaces (mean over `n_random`), near (p, p + 1) and far (> p + 1) positions.
    A label-free, task-free number measured on the same kind of difference the causal experiments patch (batch 5: does it predict capture across depth?)."""
    from src.models import runtime
    from harness.device import empty_cache, is_oom
    docs = [list(r) for r in ids][:n_pairs]
    T = len(docs[0])
    sae = to_device(sae, device)
    g = np.random.default_rng(seed)
    pos = g.integers(max(2, skip - 40), T - 2, size=len(docs))
    src = g.integers(0, T, size=len(docs))
    tg = torch.Generator().manual_seed(seed + 1)
    acc = dict(num=0.0, den=0.0, err=0.0, nn=0.0, dn=0.0, nf=0.0, df=0.0, rows=0, rnd=np.zeros(n_random), rden=np.zeros(n_random))
    d = int(sae.b_dec.shape[0])
    U = [torch.linalg.qr(torch.randn(d, rank, generator=tg, dtype=torch.float64))[0] for _ in range(n_random)]
    a = 0
    while a < len(docs):
        n = budget.rows_for(T)
        try:
            t = torch.tensor(docs[a:a + n], dtype=torch.long, device=device)
            B = len(t)
            ar = torch.arange(B, device=device)
            p = torch.as_tensor(pos[a:a + B], device=device)
            new = t[ar, torch.as_tensor(src[a:a + B], device=device)]
            new = torch.where(new == t[ar, p], (new + 1) % (int(t.max()) + 1), new)
            t2 = t.clone()
            t2[ar, p] = new
            x, x2 = runtime.resid_at(model, t, layer), runtime.resid_at(model, t2, layer)
            col = torch.arange(T, device=device)[None, :]
            keep = ((col >= p[:, None]) & (col >= skip))[:, skip:]
            near = ((col >= p[:, None]) & (col <= p[:, None] + 1) & (col >= skip))[:, skip:]
            xa, xb = x[:, skip:].float(), x2[:, skip:].float()
            ha, _, _ = decompose(sae, xa.reshape(-1, d), device=device)
            hb, _, _ = decompose(sae, xb.reshape(-1, d), device=device)
            dx = (xa - xb).reshape(-1, d)[keep.reshape(-1)].double().cpu()
            dh = (ha - hb).reshape(-1, d)[keep.reshape(-1)].double().cpu()
            nr = near.reshape(-1)[keep.reshape(-1)].cpu()
        except Exception as e:  # noqa: BLE001
            if is_oom(e) and budget.shrink():
                empty_cache()
                continue
            raise
        if len(dx):
            acc["num"] += float((dx * dh).sum())
            acc["den"] += float((dx * dx).sum())
            acc["err"] += float(((dh - dx) ** 2).sum())
            acc["nn"] += float((dx[nr] * dh[nr]).sum())
            acc["dn"] += float((dx[nr] ** 2).sum())
            acc["nf"] += float((dx[~nr] * dh[~nr]).sum())
            acc["df"] += float((dx[~nr] ** 2).sum())
            acc["rows"] += len(dx)
            for i, u in enumerate(U):
                pa, pb = dx @ u, dh @ u
                acc["rnd"][i] += float((pa * pb).sum())
                acc["rden"][i] += float((pa * pa).sum())
        a += B
    nan = float("nan")
    return {"gamma_generic": acc["num"] / acc["den"] if acc["den"] else nan, "reldiff_generic": acc["err"] / acc["den"] if acc["den"] else nan,
            "gamma_generic_rand": float(np.mean(acc["rnd"] / np.maximum(acc["rden"], 1e-30))) if acc["rows"] else nan,
            "gamma_generic_near": acc["nn"] / acc["dn"] if acc["dn"] else nan, "gamma_generic_far": acc["nf"] / acc["df"] if acc["df"] else nan,
            "n_diff_rows": acc["rows"]}
