#!/usr/bin/env python
"""Draw the paper-facing figures from paper_artifacts/tables only (no raw runs needed):

    python scripts/make_figures.py                       # paper_artifacts/tables -> paper_artifacts/figures/{png,pdf} + CAPTIONS.md
    python scripts/make_figures.py --tables T --out O

Palette: Okabe-Ito (colour-blind safe); tasks keep one colour everywhere. Every figure is a function `fig_*` returning (fig, caption)."""
import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
C = {"people_cities": "#0072B2", "entity_track": "#D55E00", "ioi_control": "#009E73", "add_chain": "#CC79A7", "refusal": "#56B4E9", "other": "#555555"}
LBL = {"people_cities": "people-cities", "entity_track": "object tracking", "ioi_control": "IOI", "add_chain": "running sum"}
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 170, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                     "legend.frameon": False, "axes.titlesize": 9.5, "figure.constrained_layout.use": True})
T = {}


def tab(name):
    if name not in T:
        T[name] = pd.read_csv(TABLES / name)
    return T[name]


def fig_atlas():
    a = tab("T01_atlas.csv")
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.3), sharey=True)
    for k, (model, dicts) in enumerate((("gemma3-1b", ("small L0", "big L0")), ("gemma2-2b", ("16k", "65k")))):
        for task, g0 in a[a.model == model].groupby("task"):
            for d, ls in zip(dicts, ("-", "--")):
                g = g0[(g0.dictionary == d) & (g0.no_effect == 0)].sort_values("layer")
                ax[k].plot(g.layer, g.capture, ls, color=C[task], lw=1.5, label=f"{LBL[task]} {d}" if True else None)
                if d == dicts[0]:
                    ax[k].fill_between(g.layer, g.capture - 2 * g.capture_sd, g.capture + 2 * g.capture_sd, color=C[task], alpha=0.12, lw=0)
        ax[k].axhline(1, color="k", lw=0.6)
        ax[k].set_title({"gemma3-1b": "Gemma 3 1B (26 layers; band = 2 x seed sd)", "gemma2-2b": "Gemma 2 2B (even layers 2-24)"}[model])
        ax[k].set_xlabel("layer")
    ax[0].set_ylabel("capture of the rank-8 DAS subspace\n(feature-only / full write-back)")
    ax[1].legend(fontsize=6.5, ncol=2, loc="lower left")
    return fig, "Fig 1. Capture of the causal subspace by depth. Gemma 3 dips at mid depth in all three tasks (minima at normalised depth 0.52-0.60); Gemma 2 declines toward the last layers (object tracking has its own mid dip). Solid: small L0 / 16k; dashed: big L0 / 65k. Values above 1 are overshoot (the repaired write-back moves the output more than the full one)."


def fig_gap():
    a = tab("T01_atlas.csv")
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.0), sharey=True)
    for k, (model, d0) in enumerate((("gemma3-1b", "small L0"), ("gemma2-2b", "16k"))):
        for task, g in a[(a.model == model) & (a.dictionary == d0)].groupby("task"):
            g = g.sort_values("layer")
            ax[k].plot(g.layer, g.gap_feat_A_errB_nldr, color=C[task], lw=1.5, label=LBL[task])
        ax[k].set_title(model)
        ax[k].set_xlabel("layer")
    ax[0].set_ylabel("feature-only gap  NLDR(full) - NLDR(feat only)")
    ax[0].legend(fontsize=7)
    return fig, "Fig 2. The task state lost when only the dictionary's reconstruction is copied (feature-only gap) by depth. It rises exactly where capture falls (Gemma 3, mid depth) and keeps rising to the last layers on Gemma 2 (people-cities, IOI)."


def fig_variance():
    v = tab("T02_variance_decomposition.csv").set_index("Unnamed: 0")
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    x = np.arange(len(v))
    ax.bar(x - 0.2, v.iloc[:, 0], 0.4, color="#0072B2", label=v.columns[0])
    ax.bar(x + 0.2, v.iloc[:, 1], 0.4, color="#E69F00", label=v.columns[1])
    ax.set_xticks(x)
    ax.set_xticklabels(v.index, rotation=20, ha="right")
    ax.set_ylabel("share of capture variance (R$^2$)")
    ax.legend()
    return fig, "Fig 3. Variance of capture explained by layer, task and dictionary variant (masked cells). Depth dominates on Gemma 3 (0.57 layer vs 0.06 task); Gemma 2 is more task-dependent (0.47 / 0.21)."


def fig_pairs():
    p = tab("T12_pair_level_shortfall.csv")
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.0))
    for task, g in p.groupby("task"):
        g = g.sort_values("layer")
        ax[0].plot(g.layer, g.frac_keep70, "o-", ms=3, color=C[task], label=LBL.get(task, task))
        ax[1].plot(g.layer, g.share_top20, "o-", ms=3, color=C[task])
    ax[0].set_ylabel("share of pairs keeping >= 70 % of the subspace effect")
    ax[1].set_ylabel("share of total shortfall carried by the worst 20 % of pairs")
    for x in ax:
        x.set_xlabel("layer")
    ax[0].legend(fontsize=7)
    return fig, "Fig 4. The loss is diffuse across pairs. At the Gemma 3 dip layers almost no pair keeps 70 % of the effect and the worst 20 % of pairs carry only 30-40 % of the shortfall (rank-8 DAS, per pair)."


def fig_alignment():
    g3, g2 = tab("T07_alignment_whole_gemma3.csv"), tab("T07b_alignment_whole_gemma2.csv")
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.0), sharey=True)
    for k, (g, t) in enumerate(((g3, "Gemma 3 1B (people-cities, object tracking, IOI mean)"), (g2, "Gemma 2 2B (3 tasks mean)"))):
        g = g.sort_values("layer")
        ax[k].plot(g.layer, g.gamma_whole, "-", color="#222222", lw=2, label=r"gain $\gamma=\langle d\hat x,dx\rangle/|dx|^2$")
        ax[k].plot(g.layer, g.cos, "--", color="#0072B2", label="cosine(d$\\hat x$, dx)")
        ax[k].plot(g.layer, g.length_ratio, ":", color="#D55E00", lw=1.8, label=r"length ratio $|d\hat x|^2/|dx|^2$")
        ax[k].axhline(1, color="k", lw=0.5)
        ax[k].set_title(t)
        ax[k].set_xlabel("layer")
    ax[0].legend(fontsize=7)
    return fig, "Fig 5. The reconstructed WHOLE difference between two minimal-pair prompts has about the right length (ratio ~ 1) but a worse direction at depth (cosine 0.55-0.7): the deficit is a direction deficit, which is why no scalar gain helps."


def fig_along_u():
    t = tab("T08_along_U_gemma3.csv")
    t2 = tab("T08b_along_U_gemma2_P42.csv")
    fig, ax = plt.subplots(2, 3, figsize=(9.6, 5.2), sharex="col")
    for r, (d, name) in enumerate(((t, "Gemma 3 1B"), (t2, "Gemma 2 2B"))):
        for c, (col, ttl) in enumerate((("gamma_U", "gain along U"), ("cos_U", "cosine along U"), ("length_U", "length ratio along U"))):
            for task, g in d.groupby("task"):
                g = g.sort_values("layer")
                ax[r, c].plot(g.layer, g[col], "o-", ms=3, color=C[task], label=LBL[task])
                if c == 0:
                    ax[r, c].plot(g.layer, g.capture, ":", color=C[task], lw=1.3)
            ax[r, c].set_title(f"{name}: {ttl}")
            ax[r, c].axhline(1, color="k", lw=0.5)
    ax[1, 1].set_xlabel("layer")
    ax[0, 0].legend(fontsize=7)
    return fig, "Fig 6. Along the task's DAS subspace the reconstructed difference is aligned (cosine 0.85-1.0) but attenuated (length 0.3-0.9); the gain tracks capture (dotted) for people-cities / IOI (Gemma 3) and all tasks (Gemma 2). Object tracking on Gemma 3 looks perfect on the span-wide statistic: see Fig 7."


def fig_last_row():
    d = tab("T16_along_U_by_row_group_gemma3.csv")
    d = d[d.task == "entity_track"]
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 2.9))
    for grp, ls, lab in (("all", "-", "all rows"), ("last", "-", "answer token (last row)")):
        g = d[d.group == grp].sort_values("layer")
        col = "#222222" if grp == "all" else "#D55E00"
        ax[0].plot(g.layer, g.cos_U, "o-", ms=3, color=col, label=lab)
        ax[1].plot(g.layer, g.gamma_U, "o-", ms=3, color=col)
        if grp == "all":
            ax[2].plot(g.layer, g.dx_energy_share, "o-", ms=3, color="#222222", label="all")
    g = d[d.group == "last"].sort_values("layer")
    ax[2].plot(g.layer, g.dx_energy_share, "o-", ms=3, color="#D55E00", label="last row")
    ax[2].set_yscale("log")
    base = d[d.group == "all"].sort_values("layer")
    for a_ in ax[:2]:
        a_.plot(base.layer, base.capture, ":", color="#0072B2", lw=1.8, label="capture")
    ax[0].set_title("cosine along U")
    ax[1].set_title("gain along U")
    ax[2].set_title("share of difference energy")
    for a_ in ax:
        a_.set_xlabel("layer")
    ax[0].legend(fontsize=7)
    return fig, "Fig 7. Object tracking (Gemma 3): the span-wide statistics are dominated by context rows (answer-token energy share 0.1-4 %); on the answer token the cosine and the gain fall to 0.43 / 0.31 at the L15 dip and recover at L17, following capture (dotted)."


def fig_ladder():
    l = tab("T03_ladder_cells.csv")
    rungs = ["d_lin", "d_rlin", "d_linxh", "d_clin"]
    names = ["lin\n(ridge on x)", "rlin\n(random map\nof lin's norm)", "linxh\n(on the\nreconstruction)", "clin\n(on the\nactive codes)"]
    groups = (("Gemma 3 1B small L0 (P50)", l[l.exp == "P50"]), ("Gemma 3 dense L0 (P52)", l[l.exp == "P52"]), ("Gemma 2 16k (P51)", l[l.exp == "P51"]), ("Gemma 2 65k (P54)", l[l.exp == "P54"]))
    fig, ax = plt.subplots(1, 4, figsize=(11, 3.1), sharey=True)
    rng = np.random.default_rng(0)
    for a_, (ttl, g) in zip(ax, groups):
        for i, r in enumerate(rungs):
            if r not in g:
                continue
            v = g[r].dropna().values
            a_.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=14, alpha=0.7, color=["#009E73", "#999999", "#0072B2", "#D55E00"][i])
            a_.hlines(np.median(v), i - 0.3, i + 0.3, color="k", lw=1.6)
        a_.axhline(0, color="k", lw=0.6)
        a_.axhline(0.15, color="#009E73", lw=0.8, ls="--")
        a_.set_xticks(range(4))
        a_.set_xticklabels(names, fontsize=6.5)
        a_.set_title(ttl)
    ax[0].set_ylabel("change in capture (add-on - plain)")
    return fig, "Fig 8. THE LADDER. Each point is a (task, layer) cell. A ridge on x fitted on generic text (lin) raises capture (+0.12...+0.52); a random map of the same norm (rlin) does not; maps of the reconstruction (linxh) or of the active codes (clin) lower it. Medians as bars; dashed = the +0.15 decision line. Same pattern on both models, a denser Gemma 3 dictionary and a wider Gemma 2 dictionary."


def fig_lin_by_layer():
    c = tab("T04_repair_cells_batch5.csv")
    c = c[c.exp.isin(["P50", "P51"])]
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.1))
    for k, (exp, t) in enumerate((("P50", "Gemma 3 1B"), ("P51", "Gemma 2 2B"))):
        d = c[c.exp == exp]
        for task, g in d.groupby("task"):
            pl = g[g.addon.isna() | (g.addon == "")].sort_values("layer")
            li = g[g.addon == "lin"].sort_values("layer")
            ax[k].plot(pl.layer, pl.capture, "o--", ms=3, color=C[task], label=f"{LBL.get(task, task)} plain")
            ax[k].plot(li.layer, li.capture, "o-", ms=3, color=C[task], label=f"{LBL.get(task, task)} + lin")
        ax[k].axhline(1, color="k", lw=0.5)
        ax[k].set_title(t)
        ax[k].set_xlabel("layer")
    ax[0].set_ylabel("capture")
    ax[0].legend(fontsize=6.2, ncol=1)
    return fig, "Fig 9. Capture with and without lin. The linear skip lifts the dip (Gemma 3 mid depth) toward 1 and overshoots at late layers; the repair is proportional to the deficit (cap_after = 0.61 + 0.56 cap_before, n = 58)."


def fig_ce_capture():
    a = tab("T17_ce_per_capture_gemma3_addons.csv")
    a = a[a.addon.isin(["lin", "rlin", "linxh", "clin"])]
    tr = tab("T14_training_cells.csv")
    from make_train import family
    tr = tr.assign(fam=[family(b) for b in tr.base])
    plain = tr[tr.addon.isna() | (tr.addon == "")]
    gcap = plain[plain.fam == "gs"].groupby(["task", "layer"]).capture.mean()
    gce = plain[plain.fam == "gs"].groupby(["task", "layer"]).ce_delta.mean()
    rows = [(r.fam, r.capture - gcap[(r.task, r.layer)], r.ce_delta - gce[(r.task, r.layer)]) for r in plain[plain.fam.isin(["klft", "klftr", "mseft"])].itertuples()
            if (r.task, r.layer) in gcap.index]
    ft = pd.DataFrame(rows, columns=["fam", "dcap", "dce"])
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    for ad, col in (("lin", "#009E73"), ("rlin", "#999999"), ("linxh", "#0072B2"), ("clin", "#D55E00")):
        g = a[a.addon == ad]
        ax.scatter(g.d_ce, g.dcapture, s=16, color=col, alpha=0.75, label=f"{ad} (Gemma 3)")
    for fam, col, mk in (("klft", "#CC79A7", "s"), ("klftr", "#CC79A7", "s"), ("mseft", "#E69F00", "^")):
        g = ft[ft.fam == fam]
        ax.scatter(g.dce, g.dcap, s=30, color=col, marker=mk, edgecolor="k", lw=0.5, label=("KL+MSE fine-tune (Gemma 2)" if fam == "klft" else ("MSE-only fine-tune (Gemma 2)" if fam == "mseft" else None)))
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlabel("change in held-out CE delta (nats; < 0 = better reconstruction)")
    ax.set_ylabel("change in capture")
    ax.legend(fontsize=7)
    return fig, "Fig 10. Capture gained per unit of reconstruction quality gained. lin buys +0.34 capture for -0.08 nats; KL fine-tuning buys +0.02..0.05 for -0.03...-0.045 nats (+0.22 at one cell); rlin and the reconstruction / code maps raise CE without raising capture. The linear skip is not simply 'a better reconstruction'."


def fig_oracle():
    o = tab("T05_oracle_kcurve_and_lin.csv")
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.1), sharey=True)
    for k, (m, t) in enumerate((("gemma3-1b", "Gemma 3 1B"), ("gemma2-2b", "Gemma 2 2B"))):
        d = o[o.model == m]
        for (task, layer), g in d.groupby(["task", "layer"]):
            orc = g[g.rung.str.startswith("oracle")].sort_values("k")
            if len(orc) == 0:
                continue
            ax[k].plot(orc.k, orc.closure_ref.clip(upper=1.2), "o-", ms=3, lw=1, color=C[task], alpha=0.8)
            lin = g[g.rung == "lin"]
            if len(lin):
                ax[k].scatter([max(orc.k) * 1.3], [min(1.2, float(lin.closure_ref.iloc[0]))], marker="*", s=40, color=C[task], zorder=5)
        ax[k].set_xscale("log")
        ax[k].set_title(t)
        ax[k].set_xlabel("k (oracle top-variance error directions)")
    ax[0].set_ylabel("share of the feature-only gap closed")
    return fig, "Fig 11. The causal error is high-rank. The oracle projection of the true error on its top-k variance directions closes almost nothing at k <= 128 and reaches 1 only at k = d (sanity cell). Stars: the label-free full-rank lin (right edge). Lines are (task, layer) cells."


def fig_switch():
    s = tab("T06_switch_decomposition_gemma3.csv").sort_values("layer")
    s2 = tab("T06b_switch_decomposition_gemma2.csv").sort_values("layer")
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.0), sharey=True)
    for a_, d, t in ((ax[0], s, "Gemma 3 1B"), (ax[1], s2, "Gemma 2 2B")):
        a_.plot(d.layer, d.gamma_whole, "k-", lw=2, label="whole reconstruction")
        a_.plot(d.layer, d.gamma_both, "o-", ms=3, color="#0072B2", label="latents active on both sides")
        a_.plot(d.layer, d.gamma_switch, "o-", ms=3, color="#D55E00", label="latents switching on / off")
        a_.plot(d.layer, d.gamma_nothr, "s--", ms=3, color="#999999", label="thresholds removed (dense ReLU)")
        a_.axhline(1, color="k", lw=0.5)
        a_.set_title(t)
        a_.set_xlabel("layer")
    ax[0].set_ylabel(r"gain $\gamma$ of the reconstructed difference")
    ax[0].legend(fontsize=6.8)
    return fig, "Fig 12. Where the reconstructed difference lives: almost entirely in latents that switch on or off (orange), not in magnitude changes of latents active on both sides (blue). Removing the thresholds overshoots on Gemma 3 and gets most of the way on Gemma 2; threshold-scaled decodes are not valid reconstructions, so 'below the threshold' is not claimed."


def fig_training():
    from make_train import family
    t = tab("T14_training_cells.csv")
    t = t.assign(fam=[family(b) for b in t.base])
    p = t[t.addon.isna() | (t.addon == "")]
    order = ["gs", "klft", "klftr", "mseft", "klftd1", "klftd3", "klftd10", "mseftd1"]
    names = ["Gemma\nScope", "KL+MSE", "KL+MSE\nseed 2", "MSE\nonly", "KL+diff\n$\\lambda$1", "KL+diff\n$\\lambda$3", "KL+diff\n$\\lambda$10", "MSE+diff\n$\\lambda$1"]
    cells = sorted(p.groupby(["task", "layer"]).groups)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
    w = 0.8 / len(cells)
    for i, (task, layer) in enumerate(cells):
        g = p[(p.task == task) & (p.layer == layer)].groupby("fam")
        ax[0].bar(np.arange(len(order)) + i * w, [g.capture.mean().get(f, np.nan) for f in order], w, color=C[task], alpha=0.35 + 0.65 * (layer / 24), label=f"{LBL[task]} L{layer}")
    ce = p.groupby(["layer", "fam"]).ce_delta.mean().unstack("fam")
    for j, layer in enumerate(sorted(ce.index)):
        ax[1].bar(np.arange(len(order)) + j * 0.27, [ce.loc[layer].get(f, np.nan) for f in order], 0.27, label=f"L{layer}")
    for a_ in ax:
        a_.set_xticks(np.arange(len(order)) + 0.4)
        a_.set_xticklabels(names, fontsize=6.5)
    ax[0].set_ylabel("capture")
    ax[1].set_ylabel("held-out CE delta (nats)")
    ax[0].legend(fontsize=5.8, ncol=2)
    ax[1].legend(fontsize=7)
    return fig, "Fig 13. Training the dictionary (Gemma 2 2B, 16k). KL+MSE fine-tuning raises capture a little (most at people-cities L24) and lowers CE; the MSE-only control equals Gemma Scope; the difference-aware loss lowers capture and raises CE (R11)."


def fig_noise():
    n = tab("T10_noise_protocol.csv")
    n = n[n.addon.isna() | (n.addon == "")].sort_values("layer")
    n = n[n.get("perturb_delta").notna()] if "perturb_delta" in n else n
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.plot(n.layer, n.ce_delta, "o-", ms=3, color="#222222", label="SAE error (splice)")
    ax.plot(n.layer, n.perturb_delta, "o-", ms=3, color="#999999", label="equal-norm isotropic noise alone")
    if "shuffle_delta" in n:
        ax.plot(n.layer, n.shuffle_delta, "o-", ms=3, color="#D55E00", label="same error on the wrong token")
    ax.set_xlabel("layer")
    ax.set_ylabel("held-out CE increase (nats)")
    ax.legend(fontsize=7)
    return fig, "Fig 14. Noise protocol (Gemma 3 1B small L0). The SAE error costs less than equal-norm noise at most layers (opposite sign to Gemma 2 and to Gurnee's report) yet about twice as much when attached to the wrong token: the error is token-specific and benign on its own token."


def fig_metrics():
    m = tab("T11_metric_vs_capture.csv")
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    y = np.arange(len(m))[::-1]
    ax.errorbar(m.rho, y, xerr=[m.rho - m.lo, m.hi - m.rho], fmt="o", color="#0072B2", capsize=2)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(m.metric)
    ax.set_xlabel("Spearman with capture across depth (3-layer-block bootstrap 95 % CI)")
    return fig, "Fig 15. No fidelity metric is a demonstrated predictor of capture across depth (all intervals span 0; effective n ~ 6-13: underpowered, not shown null). Only splice / noise-alone (13 layers) excludes 0."


def fig_placebo():
    p = tab("T09_placebo_vs_real.csv").sort_values("layer")
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    ax.plot(p.layer, p.gamma_whole_real, "o-", ms=3, color="#0072B2", label="real pairs (answer changes)")
    ax.plot(p.layer, p.gamma_whole_placebo, "o-", ms=3, color="#E69F00", label="placebo pairs (answer unchanged)")
    ax.plot(p.layer, p.gamma_rand_mean_real, ":", color="#555555", label="random 8-d subspace (real pairs)")
    ax.set_xlabel("layer")
    ax.set_ylabel("gain of the reconstructed difference")
    ax.legend(fontsize=7)
    return fig, "Fig 16. The deficit is not specific to the answer-relevant difference: placebo pairs and random subspaces show the same gain curve (within 0.07 at 8 of 13 layers; people-cities, Gemma 3)."


def _final_ladder():
    return pd.concat([tab("T18_final_ladder_P62.csv").assign(model="Gemma 3 1B"), tab("T18_final_ladder_P63.csv").assign(model="Gemma 2 2B")])


def fig_final_ladder():
    l = _final_ladder()
    rungs = ["d_lin", "d_slin", "d_plin", "d_rlin", "d_linr256", "d_linr64", "d_linr16", "d_linr4"]
    names = ["lin\n(x)", "slin\n(sub-thr.\npart)", "plin\n(other\ntoken's x)", "rlin\n(random\nmap)", "lin\nrank 256", "rank\n64", "rank\n16", "rank\n4"]
    cols = ["#009E73", "#E69F00", "#999999", "#999999", "#56B4E9", "#56B4E9", "#56B4E9", "#56B4E9"]
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.2), sharey=True)
    rng = np.random.default_rng(1)
    for a_, (m, g) in zip(ax, l.groupby("model")):
        for i, r in enumerate(rungs):
            v = g[r].dropna().values
            a_.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=16, alpha=0.75, color=cols[i])
            a_.hlines(np.median(v), i - 0.3, i + 0.3, color="k", lw=1.6)
        a_.axhline(0, color="k", lw=0.6)
        a_.axhline(0.15, color="#009E73", lw=0.8, ls="--")
        a_.set_xticks(range(len(rungs)))
        a_.set_xticklabels(names, fontsize=6.3)
        a_.set_title(m)
    ax[0].set_ylabel("change in capture (add-on - plain)")
    return fig, "Fig 17. THE FINAL LADDER, controls in the same run as lin. Only reading x (lin) or the sub-threshold part of the encoder's pre-activations (slin) repairs capture; the same map on another token's x (plin) and a random map of the same norm (rlin) do nothing; a rank-256 truncation of lin recovers well under half of it. Gemma 3 L13/15/17 (9 cells) and Gemma 2 L12/18 (6 cells)."


def fig_rank_curve():
    l = _final_ladder()
    ranks = [4, 16, 64, 256]
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.0), sharey=True)
    for a_, (m, g) in zip(ax, l.groupby("model")):
        for _, r in g.iterrows():
            ys = [r[f"d_linr{k}"] for k in ranks] + [r["d_lin"]]
            a_.plot(ranks + [1152 if m.startswith("Gemma 3") else 2304], ys, "o-", ms=3, lw=1, color=C.get(r["task"], "#555"), alpha=0.8)
        a_.set_xscale("log")
        a_.set_title(m)
        a_.set_xlabel("rank of the correction (last point = full rank, lin)")
    ax[0].set_ylabel("change in capture")
    return fig, "Fig 18. How many dimensions does the repair need? A rank-256 truncation of the full-rank ridge on x recovers 10-35 % of the gain (d = 1152 / 2304): the information that matters is high-rank, as the oracle curve (Fig 11) also showed. One line per (task, layer) cell."


def fig_scaling():
    sc = pd.concat([tab("T19_oracle_scaling_P60.csv").assign(model="Gemma 3 1B"), tab("T19_oracle_scaling_P61.csv").assign(model="Gemma 2 2B")])
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    xs = [1, 1.25, 1.5, 2, 3]
    for task, g in sc[(sc.model == "Gemma 3 1B") & (sc.layer.isin([13, 15]))].groupby("task"):
        for _, r in g.iterrows():
            ax[0].plot(xs, [r[f"s{x}"] for x in (100, 125, 150, 200, 300)], "o-", ms=3, color=C[task], alpha=0.9 if r.layer == 15 else 0.45, label=f"{LBL[task]} L{r.layer}")
    ax[0].axhline(1, color="k", lw=0.6)
    ax[0].set_xlabel("scale of the reconstructed U-component")
    ax[0].set_ylabel("capture")
    ax[0].set_title("capture vs oracle scale (Gemma 3, dip layers)")
    ax[0].legend(fontsize=5.8, ncol=2)
    for model, mk in (("Gemma 3 1B", "o"), ("Gemma 2 2B", "s")):
        g = sc[sc.model == model]
        for task, gg in g.groupby("task"):
            ax[1].scatter(1 / gg.s100.clip(lower=0.05), gg.s_star, s=22, marker=mk, color=C[task], alpha=0.85)
    ax[1].plot([1, 3], [1, 3], "k--", lw=0.8)
    ax[1].set_xlabel("1 / capture at scale 1")
    ax[1].set_ylabel("scale at which capture reaches 1")
    ax[1].set_title("pure attenuation: s* = 1 / capture (circles G3, squares G2)")
    g3 = sc[sc.model == "Gemma 3 1B"]
    for task, gg in g3.groupby("task"):
        gg = gg.sort_values("layer")
        ax[2].plot(gg.layer, gg.s_star, "o-", ms=3, color=C[task], label=LBL[task])
    ax[2].set_xlabel("layer")
    ax[2].set_ylabel("oracle gain along U (s*)")
    ax[2].set_title("the attenuation factor by depth (Gemma 3)")
    ax[2].legend(fontsize=7)
    return fig, "Fig 19. Pure attenuation along the task subspace. Scaling up the reconstructed U-component raises capture almost linearly (left); the scale that restores capture to 1 equals 1 / capture (middle: points on the diagonal, r = 0.95, median ratio 0.98), including object tracking at its L15 dip, which needs a factor 2.5 (right). The attenuation is task-subspace-specific: a generic-text gain is ~1 (R10)."


def fig_control_fidelity():
    f = tab("T22_control_fidelity.csv")
    order = ["base", "lin", "slin", "linr256", "linr64", "linr16", "linr4", "plin", "rlin"]
    fig, ax = plt.subplots(1, 3, figsize=(11, 2.9))
    for a_, (col, ttl) in zip(ax, (("ce_delta", "held-out CE delta (nats)"), ("fvu", "fraction of variance unexplained"), ("gamma_generic", "generic difference gain"))):
        for j, (e, c) in enumerate((("P62", "#0072B2"), ("P63", "#E69F00"))):
            m = f[f.exp == e].groupby("addon")[col].mean()
            a_.bar(np.arange(len(order)) + j * 0.4 - 0.2, [m.get(o, np.nan) for o in order], 0.4, color=c, label=("Gemma 3 1B" if e == "P62" else "Gemma 2 2B"))
        a_.set_xticks(range(len(order)))
        a_.set_xticklabels(order, rotation=45, ha="right", fontsize=7)
        a_.set_title(ttl)
        if col == "ce_delta":
            a_.set_yscale("symlog", linthresh=0.1)
    ax[0].legend(fontsize=7)
    return fig, "Fig 20. What each repair does to the dictionary itself. lin and slin lower CE and FVU and raise the generic difference gain (0.71 -> 0.92-0.94); plin (another token's x) and rlin (random map) make the reconstruction worse; truncated lin barely moves it. slin, which reads only what the JumpReLU zeroes, is as good as full lin."


def fig_estimators():
    e = pd.concat([tab("T20_estimators_P60.csv").assign(model="Gemma 3 1B"), tab("T20_estimators_P61.csv").assign(model="Gemma 2 2B")])
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.3), sharex=True, sharey=True)
    for a_, col, ttl in ((ax[0], "das1", "rank-1 DAS"), (ax[1], "diffmean", "rank-1 difference of means")):
        for task, g in e.groupby("task"):
            a_.scatter(g.das8, g[col], s=18, color=C[task], alpha=0.85, label=LBL.get(task, task))
        a_.plot([-1, 1.1], [-1, 1.1], "k--", lw=0.7)
        a_.set_xlabel("capture, rank-8 DAS (3 seeds)")
        a_.set_title(ttl)
        a_.set_ylim(-1.1, 1.2)
    ax[0].set_ylabel("capture with the other estimator")
    ax[0].legend(fontsize=7)
    return fig, "Fig 21. Estimator robustness. Rank-1 DAS agrees with the rank-8 DAS captures (Spearman 0.8, mean |diff| 0.10); the difference of means does not (0.1-0.4, negative where the full effect is small): it is not a valid causal-direction estimator for these multi-dimensional tasks, so capture is stated for DAS."


def fig_last_row_final():
    d = tab("T21_along_U_by_row_group_final.csv")
    d = d[d.exp == "P60"]
    fig, ax = plt.subplots(1, 3, figsize=(10.4, 3.0), sharey=True)
    for a_, (task, g) in zip(ax, d.groupby("task")):
        for grp, col, lab in (("all", "#222222", "all rows"), ("last", "#D55E00", "answer token")):
            x = g[g.group == grp].sort_values("layer")
            a_.plot(x.layer, x.gamma_U, "o-", ms=3, color=col, label=f"gain along U, {lab}")
        x = g[g.group == "all"].sort_values("layer")
        a_.plot(x.layer, x.capture, ":", color="#0072B2", lw=2, label="capture")
        a_.set_title(LBL.get(task, task))
        a_.set_xlabel("layer")
    ax[0].legend(fontsize=6.3)
    return fig, "Fig 22. On Gemma 3 the gain of the reconstruction along U measured on the ANSWER TOKEN tracks capture in all three tasks (Spearman 0.83 / 0.77 / 0.83), while the span-wide statistic (dominated by context rows) fails for object tracking. P60 plain dictionaries."


FIGS = [fig_atlas, fig_gap, fig_variance, fig_pairs, fig_alignment, fig_along_u, fig_last_row, fig_ladder, fig_lin_by_layer, fig_ce_capture, fig_oracle, fig_switch, fig_training, fig_noise, fig_metrics, fig_placebo, fig_final_ladder, fig_rank_curve, fig_scaling, fig_control_fidelity, fig_estimators, fig_last_row_final]


def main() -> int:
    global TABLES
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default=str(ROOT / "paper_artifacts" / "tables"))
    ap.add_argument("--out", default=str(ROOT / "paper_artifacts" / "figures"))
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    TABLES = Path(a.tables)
    out = Path(a.out)
    (out / "png").mkdir(parents=True, exist_ok=True)
    (out / "pdf").mkdir(parents=True, exist_ok=True)
    caps = []
    for f in FIGS:
        if a.only and a.only not in f.__name__:
            continue
        fig, cap = f()
        num = re.match(r"Fig (\d+)", cap).group(1).zfill(2)
        n = f"{num}_{f.__name__[4:]}"
        fig.savefig(out / "png" / f"{n}.png")
        fig.savefig(out / "pdf" / f"{n}.pdf")
        plt.close(fig)
        caps.append(f"### {n}\n\n![{n}](png/{n}.png)\n\n{cap}\n")
        print("drew", n)
    (out / "CAPTIONS.md").write_text("# Figures (generated by scripts/make_figures.py from ../tables)\n\n" + "\n".join(caps))
    return 0


if __name__ == "__main__":
    sys.exit(main())
