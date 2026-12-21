#!/usr/bin/env python
"""Round-2 figures: (1) calibrated patching across step sizes + capture vs sparsity by depth (main); (2) dictionary in the loop: splice vs patch by cell (appendix);
(3) routed steering dose-response (appendix); (4) label-free gain vs capture (appendix)."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
R = Path(__file__).resolve().parent.parent; O = Path(__file__).resolve().parent / "figs"
P = [0.25, 0.5, 1, 2]; rng = np.random.default_rng(0)
C = {"none": "#6b7280", "lin": "#c2410c", "isot": "#1d4ed8"}
def boot(v, B=2000):
    v = np.asarray(v, float); i = rng.integers(0, len(v), (B, len(v))); m = v[i].mean(1); return np.percentile(m, [2.5, 97.5])
for ax_ in ():
    pass
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})

# ---------- 1: calibration + L0 by depth
c = pd.read_csv(R / "analysis/batch9/x13/calibration_cells.csv"); s = pd.read_csv(R / "analysis/batch9/x13/p73_summary.csv")
p73 = pd.read_csv(R / "analysis/batch9/x13/p73_cells.csv")
fig, ax = plt.subplots(1, 2, figsize=(5.2, 2.1))
for ad, lab in (("none", "dictionary alone"), ("lin", "input ridge"), ("isot", "scalar skip")):
    d = c[c["add"] == ad]; m = np.array([d[f"cap{k}"].mean() for k in (25, 50, 100, 200)]); ci = np.array([boot(d[f"cap{k}"]) for k in (25, 50, 100, 200)])
    ax[0].plot(P, m, "-o", color=C[ad], ms=3.5, lw=1.5, label=lab); ax[0].fill_between(P, ci[:, 0], ci[:, 1], color=C[ad], alpha=0.15, lw=0)
ax[0].axhline(1, color="k", lw=0.7, ls="--"); ax[0].set_xscale("log", base=2); ax[0].set_xticks(P); ax[0].set_xticklabels(["1/4", "1/2", "1", "2"])
ax[0].set_xlabel("step size $p$"); ax[0].set_ylabel("capture (mean, 30 cells)"); ax[0].set_ylim(0.4, 1.35)
ax[0].set_title("(a) calibrated patching", fontsize=7.5); ax[0].legend(frameon=False, fontsize=6, loc="lower right", bbox_to_anchor=(1.0, 0.0), ncol=1)
cm = plt.cm.viridis(np.linspace(0.05, 0.85, 4))
for col, (L, g) in zip(cm, s.groupby("layer")):
    g = g.sort_values("l0"); ax[1].plot(g.l0, g.cap100, "-o", ms=3, lw=1.3, color=col, label=f"layer {L}")
ax[1].set_xscale("log"); ax[1].set_xticks([20, 50, 100, 200, 450]); ax[1].set_xticklabels(["20", "50", "100", "200", "450"]); ax[1].minorticks_off(); ax[1].set_xlabel("sparsity $L_0$ (active latents)"); ax[1].set_ylabel("capture at the natural step")
ax[1].set_title("(b) capture rises with $L_0$ at every depth", fontsize=7.5); ax[1].legend(frameon=False, fontsize=6.5, loc="lower right"); ax[1].set_ylim(0.55, 1)
fig.tight_layout(pad=0.4); fig.savefig(O / "fig_calib.pdf"); plt.close(fig)

# ---------- 2: splice vs patch
S = pd.read_csv(R / "analysis/batch10/x14/splice_cells.csv")
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.3))
for ex, col, lab in (("P78", "#c2410c", "Gemma 3"), ("P79", "#1d4ed8", "Gemma 2")):
    g = S[S.exp == ex]; ax[0].scatter(g.patch, g.splice, s=14, color=col, alpha=0.85, label=lab, lw=0)
ax[0].plot([0.2, 1.3], [0.2, 1.3], "k--", lw=0.7); ax[0].set_xlabel("capture, patch (SAE not in the run)"); ax[0].set_ylabel("capture, spliced run")
ax[0].set_title("(a) 30 cells: the loss persists with the SAE in the loop", fontsize=7); ax[0].legend(frameon=False, fontsize=6.5)
L = S.groupby(["exp", "layer"])[["patch", "splice", "whole_splice"]].mean().reset_index(); L["x"] = L.exp + " L" + L.layer.astype(str)
x = np.arange(len(L)); w = 0.27
for k, (col, lab) in enumerate((("patch", "patch"), ("splice", "splice"), ("whole_splice", "whole splice"))):
    ax[1].bar(x + (k - 1) * w, L[col], w, label=lab, color=["#9ca3af", "#c2410c", "#fdba74"][k])
ax[1].axhline(1, color="k", lw=0.7, ls="--"); ax[1].set_xticks(x); ax[1].set_xticklabels(L.x.str.replace("P78", "G3").str.replace("P79", "G2"), rotation=60, fontsize=6)
ax[1].set_ylabel("capture"); ax[1].set_title("(b) by layer (G3 = Gemma 3, G2 = Gemma 2)", fontsize=7); ax[1].legend(frameon=False, fontsize=6, ncol=3, loc="upper left"); ax[1].set_ylim(0, 1.45)
fig.tight_layout(pad=0.4); fig.savefig(O / "fig_splice.pdf"); plt.close(fig)

# ---------- 3: steering dose response (IOI cells carry the effect)
T = pd.read_csv(R / "analysis/batch10/x14/steer_cells.csv"); I = T[T.task == "ioi_control"]
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.3))
d0 = I[I["add"] == "none"].groupby("c")[["flip_true"]].mean()
ax[0].plot(d0.index, d0.flip_true, "-o", color="k", ms=3, lw=1.5, label="true steering")
for ad, lab in (("none", "dictionary alone"), ("lin", "input ridge"), ("isot", "scalar skip")):
    g = I[I["add"] == ad].groupby("c").flip_feat.mean(); ax[0].plot(g.index, g.values, "-o", color=C[ad], ms=3, lw=1.3, label=lab)
ax[0].set_xscale("log", base=2); ax[0].set_xticks([0.25, 0.5, 1, 2, 4]); ax[0].set_xticklabels(["1/4", "1/2", "1", "2", "4"]); ax[0].set_xlabel("steering dose $c$ (mean pair difference)"); ax[0].set_ylabel("answers flipped (IOI cells)")
ax[0].set_title("(a) flips by dose", fontsize=7.5); ax[0].legend(frameon=False, fontsize=6.3)
for ad, lab in (("none", "dictionary alone"), ("lin", "input ridge"), ("isot", "scalar skip")):
    g = I[I["add"] == ad].groupby("c")[["eff_feat", "eff_true"]].sum(); ax[1].plot(g.index, g.eff_feat / g.eff_true, "-o", color=C[ad], ms=3, lw=1.3, label=lab)
ax[1].axhline(1, color="k", lw=0.7, ls="--"); ax[1].set_xscale("log", base=2); ax[1].set_xticks([0.25, 0.5, 1, 2, 4]); ax[1].set_xticklabels(["1/4", "1/2", "1", "2", "4"])
ax[1].set_xlabel("steering dose $c$"); ax[1].set_ylabel("routed / true steering effect"); ax[1].set_title("(b) the same step-size shape", fontsize=7.5)
fig.tight_layout(pad=0.4); fig.savefig(O / "fig_steer.pdf"); plt.close(fig)

# ---------- 4: label-free gain vs capture (held-out gain matching)
G = pd.read_csv(R / "analysis/batch9/x13/gain_matched_cells.csv")
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.3))
for a, (cc, lab) in zip(ax, (("gamma_generic", "gain from generic text"), ("gamma_pairs", "gain from real pair differences"))):
    for ex, col in (("P76", "#c2410c"), ("P77", "#1d4ed8")):
        g = G[G.exp == ex]; a.scatter(g[cc], g.cap_s100, s=14, color=col, lw=0, alpha=0.85, label={"P76": "Gemma 3", "P77": "Gemma 2"}[ex])
    a.plot([0.3, 1.15], [0.3, 1.15], "k--", lw=0.7); a.set_xlabel(f"label-free gain ({lab})"); a.set_xlim(0.3, 1.15); a.set_ylim(0.3, 1.15)
    rho = G[[cc, "cap_s100"]].corr(method="spearman").iloc[0, 1]; a.set_title(f"Spearman {rho:.2f} over 30 cells", fontsize=7.5)
ax[0].set_ylabel("capture at the natural step"); ax[0].legend(frameon=False, fontsize=6.5)
fig.tight_layout(pad=0.4); fig.savefig(O / "fig_gainmatch.pdf"); plt.close(fig)
print("ok")
