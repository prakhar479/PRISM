#!/usr/bin/env python
"""Ground-truth toy for the step-size shrinkage of sparse dictionaries (CPU only; docs/NEXT_BATCH9_PLAN.md, readings T1-T4).

Question the model experiments cannot answer: is the shrinkage of small causal steps a property of SPARSE CODES, or of any compressive readout?

World. x = s * (sum_i c_i D*_i + U v + noise) in R^d: M = n_over*d ground-truth unit features D* in superposition (about 6 active per sample, log-normal magnitudes) plus a
task variable v carried by a direction (rank 1, or rank 8) U that is NOT a feature in the 'dense' regimes (a dense, low-variance causal variable spread over many atoms) and IS
an always-on feature in the 'atom' regime (the control: a variable that has its own latent). The 'answer' is a linear readout of the U-part of x, so the true effect of a step
x_B -> x_B + kappa sigma_v g (g a unit vector in U) is exact. CAPTURE(kappa) = E[g . (xhat(x+D) - xhat(x))] / E[g . D], the same ratio as the model experiments (features-only
write-back over the true write-back, along U).
Models, all trained on fresh samples of this world: six sparse architectures (ReLU+L1, TopK, BatchTopK, JumpReLU, Gated, Matryoshka) at several sparsities; controls that are
compressive but not sparse: PCA of rank r and a dense ReLU bottleneck autoencoder of width r < d, at matched FVU. Repairs: the ridge on x (lin) and the scalar re-insertion (isot,
alpha = tr(W_lin)/d). Also recorded: the Stein/regression slope of xhat on x along U (the dilution prediction) and alpha_isot, so that 'alpha_isot as a locator' can be tested where the truth is known.

    python scripts/toy_sparse_shrinkage.py --config grid            # the queue job (12 units; each unit trains 28 models of 2500 steps, 20-60 min per core)
    python scripts/toy_sparse_shrinkage.py --config quick --out /tmp/toy   # local pilot, no manifest
Output: <runs_root>/TY/<hash>/toy_results.csv + manifest.json."""
import argparse
import csv
import hashlib
import itertools
import json
import logging
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

KAPPAS = [0.0625, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]          # step in units of the variable's standard deviation; kappa = 1 is the 'natural' step
D = 64
log = logging.getLogger("toy")

SPARSITY = {      # coefficient / k per architecture (pilot-chosen to span realised L0 ~ 3..40)
    "standard": [1, 1.5, 2, 3],
    "topk": [4, 8, 16, 32],
    "batchtopk": [4, 8, 16, 32],
    "jumprelu": [0.15, 0.3, 0.6, 1.0],
    "gated": [1.5, 2, 3, 5],
    "matryoshka": [4, 8, 16, 32],
}
WIDTHS_CTRL = [16, 24, 32, 48]


def grid(name):
    if name in ("grid", "grid2"):          # grid: one world seed (12 units; the queue job); grid2: two seeds (24 units; run locally for the second seed)
        return dict(regimes=["atom", "dense", "dense8"], sigma_v=[0.15, 0.5], n_over=[2, 4], seeds=[0] if name == "grid" else [0, 1], steps=2500, sparsity=SPARSITY, ctrl=WIDTHS_CTRL, n_test=4000)
    if name == "quick":
        return dict(regimes=["dense"], sigma_v=[0.5, 1.0], n_over=[4], seeds=[0], steps=1500, sparsity={k: v[1::2] for k, v in SPARSITY.items()}, ctrl=[16, 32], n_test=2000)
    if name == "smoke":
        return dict(regimes=["dense"], sigma_v=[0.15], n_over=[2], seeds=[0], steps=30, sparsity={k: v[:1] for k, v in SPARSITY.items()}, ctrl=[16], n_test=200)
    raise SystemExit(f"unknown config {name}")


# ----------------------------------------------------------------------------------------------------------------------- world
class World:
    def __init__(self, regime, sigma_v, n_over, seed):
        import torch
        self.t = torch
        g = torch.Generator().manual_seed(1000 * seed + 17)
        M = n_over * D
        Df = torch.randn(M, D, generator=g)
        self.Df = Df / Df.norm(dim=1, keepdim=True)
        pi = 1.0 / torch.arange(1, M + 1).float() ** 0.4                      # heterogeneous feature frequencies, ~6 active per sample
        self.pi = pi * 6.0 / pi.sum()
        self.regime, self.sigma_v, self.M = regime, sigma_v, M
        k = 8 if regime == "dense8" else 1
        if regime == "atom":                                                  # the variable is the magnitude of an always-on feature (its own latent)
            self.U = self.Df[:1].T.clone()
            self.pi[0] = 0.0
        else:                                                                 # a dense direction / subspace that no single feature equals
            q, _ = torch.linalg.qr(torch.randn(D, k, generator=g))
            self.U = q
        self.k = self.U.shape[1]
        self.noise = 0.05
        self.gen = torch.Generator().manual_seed(1000 * seed + 99)
        self.scale = 1.0
        self.scale = float(math.sqrt(D / self.sample(20000).pow(2).sum(1).mean()))   # E|x|^2 = d

    def sample(self, n, with_v=True):
        torch = self.t
        mask = (torch.rand(n, self.M, generator=self.gen) < self.pi).float()
        mag = torch.exp(0.5 * torch.randn(n, self.M, generator=self.gen) - 0.125)           # log-normal, mean 1
        x = (mask * mag) @ self.Df + self.noise * torch.randn(n, D, generator=self.gen)
        if with_v:
            v = self.sigma_v * torch.randn(n, self.k, generator=self.gen)
            if self.regime == "atom":
                v = v.abs() + 0.5 * self.sigma_v * 4                        # always on, positive magnitude
            x = x + v @ self.U.T
        return x * self.scale


# ----------------------------------------------------------------------------------------------------------------------- models
def make_models():
    import torch
    from torch import nn

    class JumpFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, z, th, h):
            ctx.save_for_backward(z, th); ctx.h = h
            return z * (z > th)

        @staticmethod
        def backward(ctx, g):
            z, th = ctx.saved_tensors
            m = (z > th).to(g.dtype); K = ((z - th).abs() < ctx.h / 2).to(g.dtype)
            return g * m, (-(th / ctx.h) * K * g).sum(0), None

    class StepFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, z, th, h):
            ctx.save_for_backward(z, th); ctx.h = h
            return (z > th).to(z.dtype)

        @staticmethod
        def backward(ctx, g):
            z, th = ctx.saved_tensors
            K = ((z - th).abs() < ctx.h / 2).to(g.dtype)
            return None, (-(1.0 / ctx.h) * K * g).sum(0), None

    class SAE(nn.Module):
        def __init__(self, arch, m, coef, d=D):
            super().__init__()
            self.arch, self.m, self.coef = arch, m, coef
            W = torch.randn(m, d); W = W / W.norm(dim=1, keepdim=True)
            self.Wd = nn.Parameter(W.clone()); self.We = nn.Parameter(W.clone().T.contiguous()); self.be = nn.Parameter(torch.zeros(m)); self.bd = nn.Parameter(torch.zeros(d))
            if arch == "jumprelu":
                self.logth = nn.Parameter(torch.full((m,), math.log(0.3)))
            if arch == "gated":
                self.rmag = nn.Parameter(torch.zeros(m)); self.bmag = nn.Parameter(torch.zeros(m))
            self.register_buffer("th_b", torch.zeros(()))               # BatchTopK inference threshold (running)
            self.h = 0.1

        def pre(self, x):
            return (x - self.bd) @ self.We + self.be

        def decode(self, f):
            return f @ self.Wd + self.bd

        def encode(self, x, train=False):
            z = self.pre(x)
            a = self.arch
            if a == "standard":
                return torch.relu(z)
            if a in ("topk", "matryoshka"):
                k = int(self.coef); v, i = torch.topk(torch.relu(z), k, dim=1)
                return torch.zeros_like(z).scatter(1, i, v)
            if a == "batchtopk":
                k = int(self.coef); r = torch.relu(z)
                if train:
                    flat = r.flatten(); n = k * r.shape[0]
                    v, _ = torch.topk(flat, n); th = v[-1]
                    self.th_b = 0.99 * self.th_b + 0.01 * th.detach() if self.th_b > 0 else th.detach()
                    return r * (r >= th)
                return r * (r > self.th_b)
            if a == "jumprelu":
                return JumpFn.apply(z, self.logth.exp(), self.h)
            if a == "gated":
                gate = ((x - self.bd) @ (self.We) + self.be) > 0
                mag = (x - self.bd) @ (self.We * self.rmag.exp()) + self.bmag
                return gate.float() * torch.relu(mag)
            raise ValueError(a)

        def forward(self, x):
            return self.decode(self.encode(x))

        def loss(self, x):
            a = self.arch
            if a == "matryoshka":
                f = self.encode(x, True); m = self.m; tot = 0
                for fr in (8, 4, 2, 1):
                    mm = m // fr; tot = tot + ((x - (f[:, :mm] @ self.Wd[:mm] + self.bd)) ** 2).sum(1).mean()
                return tot / 4
            f = self.encode(x, True)
            mse = ((x - self.decode(f)) ** 2).sum(1).mean()
            if a == "standard":
                return mse + self.coef * (f * self.Wd.norm(dim=1)).sum(1).mean()
            if a == "jumprelu":
                z = self.pre(x)
                return mse + self.coef * StepFn.apply(z, self.logth.exp(), self.h).sum(1).mean()
            if a == "gated":
                pg = (x - self.bd) @ self.We + self.be
                rg = torch.relu(pg)
                aux = ((x - (rg @ self.Wd.detach() + self.bd.detach())) ** 2).sum(1).mean()
                return mse + self.coef * rg.sum(1).mean() + aux
            return mse

        @torch.no_grad()
        def renorm(self):
            self.Wd.data = self.Wd.data / self.Wd.data.norm(dim=1, keepdim=True)

    class DenseAE(nn.Module):
        def __init__(self, r, d=D):
            super().__init__()
            self.l1 = nn.Linear(d, r); self.l2 = nn.Linear(r, d)

        def forward(self, x):
            return self.l2(torch.relu(self.l1(x)))

        def loss(self, x):
            return ((x - self(x)) ** 2).sum(1).mean()

    return SAE, DenseAE


def train(model, world, steps, seed, lr=1e-3, batch=1024):
    import torch
    torch.manual_seed(seed)
    th = [p_ for n_, p_ in model.named_parameters() if n_ == "logth"]
    rest = [p_ for n_, p_ in model.named_parameters() if n_ != "logth"]
    opt = torch.optim.Adam([{"params": rest}] + ([{"params": th, "lr": 10 * lr}] if th else []), lr=lr)      # JumpReLU thresholds move 10x faster (log scale)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 - 0.9 * s / max(steps, 1))
    for _ in range(steps):
        x = world.sample(batch)
        loss = model.loss(x)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if hasattr(model, "renorm"):
            model.renorm()
    return model


class Pca:
    def __init__(self, x, r):
        self.mu = x.mean(0); u, s, vt = np.linalg.svd((x - self.mu).numpy() if hasattr(x, "numpy") else x - self.mu, full_matrices=False)
        import torch
        self.V = torch.tensor(vt[:r].T.copy()).float()

    def __call__(self, x):
        return self.mu + (x - self.mu) @ self.V @ self.V.T


# ----------------------------------------------------------------------------------------------------------------------- measurement
def measure(recon, world, n_test, fit_x):
    """base / lin / isot capture on a kappa grid, FVU, realised L0 (caller), Stein slope along U, alpha_isot."""
    import torch
    out = {}
    with torch.no_grad():
        x = world.sample(n_test)
        xh = recon(x)
        fvu = float(((x - xh) ** 2).sum() / ((x - x.mean(0)) ** 2).sum())
        eps = fit_x - recon(fit_x)
        xc = fit_x - fit_x.mean(0)
        lam = 1e-3 * float(torch.trace(xc.T @ xc)) / D
        W = torch.linalg.solve(xc.T @ xc + lam * torch.eye(D), xc.T @ (eps - eps.mean(0)))          # D x D, eps ~ x W
        alpha = float(torch.trace(W) / D)
        U = world.U; k = U.shape[1]
        gdir = torch.randn(n_test, k, generator=world.gen); gdir = gdir / gdir.norm(dim=1, keepdim=True)
        g = gdir @ U.T                                                                                 # unit vectors in span(U)
        sd = world.sigma_v * world.scale
        for kap in KAPPAS:
            delta = kap * sd * g
            num = ((recon(x + delta) - xh) * g).sum(1).mean()
            den = (delta * g).sum(1).mean()
            lin_gain = ((delta @ W) * g).sum(1).mean() / den
            out[f"cap_{kap}"] = float(num / den)
            out[f"cap_lin_{kap}"] = float(num / den + lin_gain)
            out[f"cap_isot_{kap}"] = float(num / den + alpha)
        xs = torch.cat([x, xh], 1); cov = torch.cov(xs.T)
        S = cov[:D, :D]; C = cov[D:, :D]
        G = C @ torch.linalg.inv(S + 1e-6 * torch.eye(D))
        PU = U @ U.T
        out["stein_gain"] = float(torch.trace(PU @ G @ PU) / k)
        out["alpha_isot"] = alpha
        out["fvu"] = fvu
    return out


def unit(task):
    import torch
    torch.set_num_threads(1)
    regime, sv, n_over, seed, cfgname = task
    cfg = grid(cfgname)
    SAE, DenseAE = make_models()
    world = World(regime, sv, n_over, seed)
    fit_x = world.sample(20000)
    rows = []
    base = dict(regime=regime, sigma_v=sv, n_over=n_over, seed=seed)

    def l0_of(f):
        return float((f.abs() > 1e-8).float().sum(1).mean())

    m = 8 * D
    for arch, coefs in cfg["sparsity"].items():
        for coef in coefs:
            torch.manual_seed(seed)
            mod = SAE(arch, m, coef)
            train(mod, world, cfg["steps"], seed)
            mod.eval()
            with torch.no_grad():
                l0 = l0_of(mod.encode(fit_x[:4000]))
                r = measure(lambda z: mod(z), world, cfg["n_test"], fit_x)
            rows.append({**base, "family": "sae", "arch": arch, "coef": coef, "l0": l0, **r})
    for r_ in cfg["ctrl"]:
        p = Pca(fit_x, r_)
        rr = measure(lambda z: p(z), world, cfg["n_test"], fit_x)
        rows.append({**base, "family": "pca", "arch": "pca", "coef": r_, "l0": float(r_), **rr})
        torch.manual_seed(seed)
        ae = DenseAE(r_); train(ae, world, cfg["steps"], seed); ae.eval()
        with torch.no_grad():
            rr = measure(lambda z: ae(z), world, cfg["n_test"], fit_x)
        rows.append({**base, "family": "dense_ae", "arch": "dense_ae", "coef": r_, "l0": float(r_), **rr})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="grid", choices=["grid", "grid2", "quick", "smoke"])
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out", default=None, help="write toy_results.csv here instead of the run directory (local pilots; no manifest)")
    ap.add_argument("--smoke", action="store_true", help="use the tiny config (the queue's smoke recipe)")
    ap.add_argument("--profile", default=os.environ.get("HL_PROFILE", "server"))
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    cfgname = "smoke" if a.smoke else a.config
    cfg = grid(cfgname)
    tasks = [(r, s, n, sd, cfgname) for r, s, n, sd in itertools.product(cfg["regimes"], cfg["sigma_v"], cfg["n_over"], cfg["seeds"])]
    nw = a.workers or max(1, min(len(tasks), (os.cpu_count() or 2) // 2, 8))
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(nw) as ex:
        for i, r in enumerate(ex.map(unit, tasks)):
            rows += r
            log.info("unit %d/%d done (%d rows, %.0fs)", i + 1, len(tasks), len(rows), time.time() - t0)
    fields = list(rows[0].keys())
    if a.out:
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        with (out / "toy_results.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)
        log.info("wrote %s", out / "toy_results.csv")
        return 0
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _bootstrap  # noqa: F401
    from harness import provenance
    from harness.profile import REPO_ROOT, load_profile
    prof = load_profile(a.profile); prof.apply_env()
    git = provenance.git_state()
    if git["dirty"] and not a.allow_dirty:
        raise SystemExit("working tree is dirty: commit, or pass --allow-dirty")
    ident = {"exp": "TY", "config": cfgname, "grid": {k: v for k, v in cfg.items()}, "smoke": a.smoke, "tiny": False}
    run_hash = hashlib.sha256(json.dumps(ident, sort_keys=True, default=str).encode()).hexdigest()[:12]
    run_dir = prof.root("runs_root") / "TY" / run_hash
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "toy_results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)
    (run_dir / "manifest.json").write_text(json.dumps({"exp_id": "TY", "run_hash": run_hash, "status": "complete", "smoke": a.smoke, "tiny": False, "table": "toy_results.csv",
                                                       "config": {"name": "toy_sparse_shrinkage", "identity": ident}, "git": git, "packages": provenance.packages(),
                                                       "created": provenance.now(), "wall_time_s": round(time.time() - t0, 1)}, indent=1, default=str))
    log.info("TY %s -> %s (%d rows)", run_hash, run_dir, len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
