#!/usr/bin/env python
"""Illustrative Gaussian toy: along-U gain of a JumpReLU SAE vs step size. Writes paper/figs/fig_toy.pdf (printed numbers go to stdout)."""
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
rng = np.random.default_rng(0)
d, N, n = 64, 512, 40000
spec = 1.0 / (1 + np.arange(d)) ** 0.8
Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
S = Q * np.sqrt(spec)                      # x = S g
X = rng.normal(size=(n, d)) @ S.T
We = rng.normal(size=(N, d)); We /= np.linalg.norm(We, axis=1, keepdims=True)
z = X @ We.T
sd = z.std(0)
theta = 1.2 * sd                           # threshold at ~1.2 sigma: sparse code
b = np.zeros(N)
def code(Xi): zz = Xi @ We.T; return zz * (zz > theta)
F = code(X)
Wd = np.linalg.lstsq(F, X, rcond=None)[0]  # decoder fitted by least squares (conditional-mean reconstruction)
print("L0", (F > 0).sum(1).mean(), "FVU", ((X - F @ Wd) ** 2).sum() / (X ** 2).sum())
u = rng.normal(size=d); u /= np.linalg.norm(u)
s = np.sqrt(u @ (S @ S.T) @ u)             # std of x along u
ps = np.array([0.25, 0.5, 1, 2, 4])
gain = []
for p in ps:
    dlt = p * s * u
    gain.append(float(((code(X + dlt) @ Wd - F @ Wd) @ u).mean() / (dlt @ u)))
print(dict(zip(ps, np.round(gain, 3))))
fig, ax = plt.subplots(figsize=(3.3, 2.2))
ax.plot(ps, gain, "o-", color="#D55E00", label="thresholded code (toy)")
ax.axhline(gain[2], color="grey", ls="--", lw=1, label="constant shrinkage")
ax.set_xscale("log", base=2); ax.set_xticks(ps); ax.set_xticklabels(["1/4", "1/2", "1", "2", "4"])
ax.set_xlabel("step size $p$ (multiples of $\\sigma_u$)"); ax.set_ylabel("along-$u$ gain"); ax.legend(frameon=False, fontsize=7)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(Path(__file__).parent / "figs" / "fig_toy.pdf")
