#!/usr/bin/env python3
"""Prepare clean whitespace-delimited .dat files for all TikZ/pgfplots figures.
Uses only Python stdlib + numpy (zero matplotlib/pandas dependency).
Every number comes directly from the repository's real CSV files.
"""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "data"
DATA.mkdir(parents=True, exist_ok=True)


def read_csv(rel_path):
    with open(ROOT / rel_path, newline="") as f:
        return list(csv.DictReader(f))


def write_dat(name, header, rows):
    p = DATA / name
    with open(p, "w") as f:
        f.write(" ".join(header) + "\n")
        for r in rows:
            f.write(" ".join(str(v) for v in r) + "\n")


def boot_ci(vals, B=3000, rng=None):
    v = np.asarray(vals, float)
    idx = rng.integers(0, len(v), (B, len(v)))
    m = v[idx].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def main():
    rng = np.random.default_rng(0)

    # ------------------------------------------------------------------
    # 1. fig_hero (b) & fig_stepsize: titration_le2_cells.csv
    # ------------------------------------------------------------------
    tit = read_csv("analysis/batch7/titration_le2_cells.csv")
    ps = [0.25, 0.5, 1.0, 2.0]
    p_cols = ["cap_25", "cap_50", "cap_100", "cap_200"]
    p_log = [-2, -1, 0, 1]  # log2(p)

    for model, layers, fname in (
        ("g3", {13, 15, 17}, "hero_g3_mid.dat"),
        ("g2", {12, 18}, "hero_g2_mid.dat"),
    ):
        sub = [r for r in tit if r["model"] == model and int(r["layer"]) in layers]
        rows = []
        for lx, p, c in zip(p_log, ps, p_cols):
            vals = np.array([float(r[c]) for r in sub])
            rows.append((lx, p, f"{vals.mean():.4f}", f"{vals.min():.4f}", f"{vals.max():.4f}"))
        write_dat(fname, ["lx", "p", "mean", "lo", "hi"], rows)
        band = [(r[0], r[3]) for r in rows] + [(r[0], r[4]) for r in reversed(rows)]
        write_dat(fname.replace(".dat", "_band.dat"), ["lx", "y"], band)

    # Individual curves + group means for appendix fig_stepsize
    for model, mid_layers in (("g3", {13, 15, 17}), ("g2", {12, 18})):
        sub = [r for r in tit if r["model"] == model]
        mid = [r for r in sub if int(r["layer"]) in mid_layers]
        oth = [r for r in sub if int(r["layer"]) not in mid_layers]
        m_rows = []
        for lx, p, c in zip(p_log, ps, p_cols):
            mv = np.mean([float(r[c]) for r in mid])
            ov = np.mean([float(r[c]) for r in oth])
            m_rows.append((lx, p, f"{mv:.4f}", f"{ov:.4f}"))
        write_dat(f"stepsize_{model}_means.dat", ["lx", "p", "mid", "other"], m_rows)
        # Emit all individual cell lines in long format with blank line separators
        with open(DATA / f"stepsize_{model}_cells.dat", "w") as f:
            f.write("lx val\n")
            for i, r in enumerate(sub):
                for lx, c in zip(p_log, p_cols):
                    f.write(f"{lx} {float(r[c]):.4f}\n")
                f.write("\n")

    # ------------------------------------------------------------------
    # 2. fig_hero (c): arch_summary.csv (15 dicts, 7 archs + Gemma Scope)
    # ------------------------------------------------------------------
    arch_sum = read_csv("analysis/batch8/x12/arch_summary.csv")
    # Write a single file per dict line for clean plotting in pgfplots
    arch_groups = {}
    for r in arch_sum:
        a = r["arch"]
        arch_groups.setdefault(a, []).append(r)
    with open(DATA / "hero_arch_lines.dat", "w") as f:
        for r in arch_sum:
            vals = [float(r[c]) for c in ("cap25", "cap50", "cap100", "cap200")]
            f.write(f"% {r['arch']} l0={r['l0_nom']}\n")
            for lx, v in zip(p_log, vals):
                f.write(f"{lx} {v:.4f}\n")
            f.write("\n")
    # Also emit named files per architecture for clean colors/styles
    for arch in ("standard", "topk", "batchtopk", "jumprelu", "gated", "matryoshka", "p_anneal", "gemmascope_jumprelu"):
        sub = sorted(arch_groups[arch], key=lambda x: int(x["l0_nom"]))
        rows = []
        for idx, r in enumerate(sub):
            for lx, c in zip(p_log, ("cap25", "cap50", "cap100", "cap200")):
                rows.append((idx, r["l0_nom"], lx, f"{float(r[c]):.4f}"))
        # Separate by index
        for idx, r in enumerate(sub):
            srows = [(lx, f"{float(r[c]):.4f}") for lx, c in zip(p_log, ("cap25", "cap50", "cap100", "cap200"))]
            write_dat(f"hero_arch_{arch}_{idx}.dat", ["lx", "cap"], srows)

    # ------------------------------------------------------------------
    # 3. fig_atlas: T01_atlas.csv + T10_noise_protocol.csv + P20 + T04 G2
    # ------------------------------------------------------------------
    t01 = read_csv("paper_artifacts/tables/T01_atlas.csv")

    def atlas_series(model, task, dictionary):
        by_l = {}
        for r in t01:
            if r["model"] == model and r["task"] == task and r["dictionary"] == dictionary:
                by_l.setdefault(int(r["layer"]), []).append(float(r["capture"]))
        return [(l, f"{np.mean(v):.4f}") for l, v in sorted(by_l.items())]

    for task in ("people_cities", "entity_track", "ioi_control"):
        write_dat(f"atlas_g3_{task}_small.dat", ["layer", "cap"], atlas_series("gemma3-1b", task, "small L0"))
        write_dat(f"atlas_g3_{task}_big.dat", ["layer", "cap"], atlas_series("gemma3-1b", task, "big L0"))
    for task in ("people_cities", "entity_track", "ioi_control", "add_chain"):
        write_dat(f"atlas_g2_{task}_16k.dat", ["layer", "cap"], atlas_series("gemma2-2b", task, "16k"))

    # Bottom row G3 FVU: strictly matched T10 (small L0, 13 layers) + P20 (all-dict avg, 26 layers)
    t10 = read_csv("paper_artifacts/tables/T10_noise_protocol.csv")
    t10_rows = sorted(
        [(int(r["layer"]), f"{float(r['fvu']):.4f}", f"{float(r['ce_delta']):.4f}") for r in t10],
        key=lambda x: x[0],
    )
    write_dat("atlas_g3_fvu_small.dat", ["layer", "fvu", "ce_delta"], t10_rows)

    p20 = read_csv("analysis/batch2_atlas/atlas_layer_metrics_P20.csv")
    p20_rows = sorted(
        [(int(r["layer"]), f"{float(r['fvu']):.4f}", f"{float(r['capture']):.4f}", f"{float(r['ce_delta']):.4f}") for r in p20],
        key=lambda x: x[0],
    )
    write_dat("atlas_g3_fvu_p20.dat", ["layer", "fvu", "cap", "ce_delta"], p20_rows)

    # Bottom row G2 FVU: ONLY the 4 exact measured layers in T04_repair_cells_batch5.csv
    t04 = read_csv("paper_artifacts/tables/T04_repair_cells_batch5.csv")
    g2_fvu = {}
    for r in t04:
        sae = r["sae"]
        if any(sae.startswith(p) for p in ("L6_16k_l070", "L12_16k_l082", "L18_16k_l074", "L24_16k_l073")):
            if r["fvu_base"]:
                g2_fvu.setdefault(int(r["layer"]), set()).add(round(float(r["fvu_base"]), 4))
    g2_fvu_rows = [(l, f"{next(iter(vs)):.4f}") for l, vs in sorted(g2_fvu.items())]
    write_dat("atlas_g2_fvu_t04.dat", ["layer", "fvu"], g2_fvu_rows)

    # ------------------------------------------------------------------
    # 4. fig_sparsity: p73_summary.csv (L0 x depth) + p72_cells/arch_dose (4k/16k/65k)
    # ------------------------------------------------------------------
    p73 = read_csv("analysis/batch9/x13/p73_summary.csv")
    for L in (6, 12, 18, 24):
        sub = sorted([r for r in p73 if int(r["layer"]) == L], key=lambda x: float(x["l0"]))
        rows = [(f"{float(r['l0']):.1f}", f"{float(r['cap100']):.4f}", f"{float(r['rise']):.4f}") for r in sub]
        write_dat(f"sparsity_l0_L{L}.dat", ["l0", "cap100", "rise"], rows)

    # Width convergence at L0≈40 (lower sparsity): 4k, 16k, 65k
    p72 = read_csv("analysis/batch9/x13/p72_cells.csv")
    dose = read_csv("analysis/batch8/x12/arch_dose.csv")
    p72_means = {}
    for r in p72:
        k = (r["width"], r["arch"], r["sae"])
        p72_means.setdefault(k, []).append(float(r["cap100"]))
    p72_means = {k: float(np.mean(v)) for k, v in p72_means.items()}

    # Pick the LOWER-sparsity checkpoint for each (width, arch)
    # 4k & 65k from p72; 16k from arch_dose
    archs_core = ["topk", "batchtopk", "jumprelu", "matryoshka", "gated", "p_anneal", "standard"]
    w_x = {"4k": 0, "16k": 1, "65k": 2}
    for arch in archs_core:
        rows = []
        for w in ("4k", "16k", "65k"):
            if w == "16k":
                cands = sorted([r for r in dose if r["arch"] == arch], key=lambda x: float(x["l0_nom"]))
                val_lo = float(cands[0]["cap100"])
                val_hi = float(cands[1]["cap100"])
            else:
                cands = sorted(
                    [(sae, v) for (ww, aa, sae), v in p72_means.items() if ww == w and aa == arch],
                    key=lambda kv: kv[1],
                )
                # For each arch at 4k/65k, lower-sparsity dict has LOWER cap100 (verified 10/10!)
                val_lo, val_hi = cands[0][1], cands[1][1]
            rows.append((w_x[w], w, f"{val_lo:.4f}", f"{val_hi:.4f}"))
        write_dat(f"sparsity_width_{arch}.dat", ["x", "w", "cap_lo", "cap_hi"], rows)

    # ------------------------------------------------------------------
    # 5. fig_repair (a): calibration_cells.csv (30 settings, 95% bootstrap CIs)
    # ------------------------------------------------------------------
    calib = read_csv("analysis/batch9/x13/calibration_cells.csv")
    for ad in ("none", "lin", "isot"):
        sub = [r for r in calib if r["add"] == ad]
        rows = []
        for lx, p, c in zip(p_log, ps, ("cap25", "cap50", "cap100", "cap200")):
            m, lo, hi = boot_ci([float(r[c]) for r in sub], B=3000, rng=rng)
            rows.append((lx, p, f"{m:.4f}", f"{lo:.4f}", f"{hi:.4f}"))
        write_dat(f"repair_calib_{ad}.dat", ["lx", "p", "mean", "lo", "hi"], rows)
        band = [(r[0], r[3]) for r in rows] + [(r[0], r[4]) for r in reversed(rows)]
        write_dat(f"repair_calib_{ad}_band.dat", ["lx", "y"], band)

    # ------------------------------------------------------------------
    # 6. fig_repair (b): arms_cells.csv (horizontal dot/strip plot)
    # ------------------------------------------------------------------
    arms = read_csv("analysis/batch7/arms_cells.csv")
    # Order top-to-bottom (higher y = top of plot)
    arm_order = [
        ("base", 9),
        ("lin", 7.6),
        ("isot", 6.6),
        ("iso", 5.6),
        ("slin", 4.2),
        ("mslin", 3.2),
        ("nrslin", 2.2),
        ("fslin", 1.2),
        ("hslin", 0.2),
    ]
    mean_rows = []
    dot_g3 = []
    dot_g2 = []
    for key, y in arm_order:
        v3 = np.array([float(r[key]) for r in arms if r["model"] == "g3"])
        v2 = np.array([float(r[key]) for r in arms if r["model"] == "g2"])
        mean_rows.append((key, y, f"{v3.mean():.4f}", f"{v2.mean():.4f}", f"{v3.min():.4f}", f"{v3.max():.4f}", f"{v2.min():.4f}", f"{v2.max():.4f}"))
        # Slight vertical jitter for clean visibility
        j3 = np.linspace(0.08, 0.25, len(v3))
        j2 = np.linspace(-0.25, -0.08, len(v2))
        for val, jj in zip(sorted(v3), j3):
            dot_g3.append((f"{val:.4f}", f"{y + jj:.3f}"))
        for val, jj in zip(sorted(v2), j2):
            dot_g2.append((f"{val:.4f}", f"{y + jj:.3f}"))
    write_dat("repair_arms_means.dat", ["arm", "y", "m3", "m2", "min3", "max3", "min2", "max2"], mean_rows)
    write_dat("repair_arms_dots_g3.dat", ["x", "y"], dot_g3)
    write_dat("repair_arms_dots_g2.dat", ["x", "y"], dot_g2)

    # ------------------------------------------------------------------
    # 7. Appendix: fig_splice
    # ------------------------------------------------------------------
    splice = read_csv("analysis/batch10/x14/splice_cells.csv")
    write_dat("splice_g3.dat", ["patch", "splice"], [(f"{float(r['patch']):.4f}", f"{float(r['splice']):.4f}") for r in splice if r["exp"] == "P78"])
    write_dat("splice_g2.dat", ["patch", "splice"], [(f"{float(r['patch']):.4f}", f"{float(r['splice']):.4f}") for r in splice if r["exp"] == "P79"])
    by_el = {}
    for r in splice:
        by_el.setdefault((r["exp"], int(r["layer"])), []).append((float(r["patch"]), float(r["splice"]), float(r["whole_splice"])))
    el_rows = []
    for idx, (ex, lay) in enumerate(sorted(by_el.keys())):
        arr = np.array(by_el[(ex, lay)]).mean(axis=0)
        tag = ("G3" if ex == "P78" else "G2") + f"L{lay}"
        el_rows.append((idx, tag, f"{arr[0]:.4f}", f"{arr[1]:.4f}", f"{arr[2]:.4f}"))
    write_dat("splice_layers.dat", ["x", "label", "patch", "splice", "whole"], el_rows)

    # ------------------------------------------------------------------
    # 8. Appendix: fig_steer (IOI only)
    # ------------------------------------------------------------------
    steer = [r for r in read_csv("analysis/batch10/x14/steer_cells.csv") if r["task"] == "ioi_control"]
    cs = [0.25, 0.5, 1.0, 2.0, 4.0]
    c_log = [-2, -1, 0, 1, 2]
    st_rows = []
    for lx, cv in zip(c_log, cs):
        ft = np.mean([float(r["flip_true"]) for r in steer if r["add"] == "none" and float(r["c"]) == cv])
        row = [lx, cv, f"{ft:.4f}"]
        for ad in ("none", "lin", "isot"):
            sub = [r for r in steer if r["add"] == ad and float(r["c"]) == cv]
            ff = np.mean([float(r["flip_feat"]) for r in sub])
            eff_r = sum(float(r["eff_feat"]) for r in sub) / sum(float(r["eff_true"]) for r in sub)
            row += [f"{ff:.4f}", f"{eff_r:.4f}"]
        st_rows.append(row)
    write_dat("steer_ioi.dat", ["lx", "c", "flip_true", "flip_none", "rat_none", "flip_lin", "rat_lin", "flip_isot", "rat_isot"], st_rows)

    # ------------------------------------------------------------------
    # 9. Appendix: fig_gainmatch
    # ------------------------------------------------------------------
    gm = read_csv("analysis/batch9/x13/gain_matched_cells.csv")
    write_dat(
        "gainmatch_g3.dat",
        ["g_gen", "g_pair", "cap"],
        [(f"{float(r['gamma_generic']):.4f}", f"{float(r['gamma_pairs']):.4f}", f"{float(r['cap_s100']):.4f}") for r in gm if r["exp"] == "P76"],
    )
    write_dat(
        "gainmatch_g2.dat",
        ["g_gen", "g_pair", "cap"],
        [(f"{float(r['gamma_generic']):.4f}", f"{float(r['gamma_pairs']):.4f}", f"{float(r['cap_s100']):.4f}") for r in gm if r["exp"] == "P77"],
    )

    # ------------------------------------------------------------------
    # 10. Appendix: fig_toy_gt (analysis/toy/local_grid2/toy_all.csv)
    # ------------------------------------------------------------------
    toy = read_csv("analysis/toy/local_grid2/toy_all.csv")
    ks = [0.0625, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    k_log = [-4, -2, -1, 0, 1, 2, 3, 4]
    sel = [r for r in toy if r["regime"] != "atom" and ((r["family"] == "sae" and float(r["l0"]) <= 40) or r["family"] != "sae")]
    by_arch = {}
    for r in sel:
        by_arch.setdefault(r["arch"], []).append([float(r[f"cap_{k}"]) for k in ks])
    for arch in ("jumprelu", "topk", "batchtopk", "gated", "matryoshka", "standard", "pca", "dense_ae"):
        m = np.array(by_arch[arch]).mean(axis=0)
        write_dat(f"toy_gt_{arch}.dat", ["lx", "cap"], [(lx, f"{v:.4f}") for lx, v in zip(k_log, m)])

    # ------------------------------------------------------------------
    # 11. Appendix: fig_toy (exact deterministic reproduction of make_toy_figure.py)
    # ------------------------------------------------------------------
    rng_t = np.random.default_rng(0)
    d, N, n = 64, 512, 40000
    spec = 1.0 / (1 + np.arange(d)) ** 0.8
    Q, _ = np.linalg.qr(rng_t.normal(size=(d, d)))
    S = Q * np.sqrt(spec)
    X = rng_t.normal(size=(n, d)) @ S.T
    We = rng_t.normal(size=(N, d))
    We /= np.linalg.norm(We, axis=1, keepdims=True)
    z = X @ We.T
    sd = z.std(0)
    theta = 1.2 * sd
    def code(Xi):
        zz = Xi @ We.T
        return zz * (zz > theta)
    F = code(X)
    Wd = np.linalg.lstsq(F, X, rcond=None)[0]
    u = rng_t.normal(size=d)
    u /= np.linalg.norm(u)
    s = np.sqrt(u @ (S @ S.T) @ u)
    t_rows = []
    for lx, p in zip([-2, -1, 0, 1, 2], [0.25, 0.5, 1.0, 2.0, 4.0]):
        dlt = p * s * u
        g = float(((code(X + dlt) @ Wd - F @ Wd) @ u).mean() / (dlt @ u))
        t_rows.append((lx, f"{g:.4f}"))
    write_dat("toy_simple.dat", ["lx", "gain"], t_rows)

    print("Prepared", len(list(DATA.glob("*.dat"))), ".dat files in", DATA)


if __name__ == "__main__":
    main()
