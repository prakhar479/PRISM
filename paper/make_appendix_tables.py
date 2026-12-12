#!/usr/bin/env python
"""Generate every appendix table of the paper from the repository's result tables (no hand-typed numbers).

    python paper/make_appendix_tables.py        # writes paper/tables/tab_*.tex

Sources: paper_artifacts/tables/T*.csv (batches 1-6, frozen) and analysis/batch7/*.csv (controls box). Each tab_*.tex is a longtable body to \\input in appendix.tex."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "paper_artifacts" / "tables"
B7 = ROOT / "analysis" / "batch7"
OUT = ROOT / "paper" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def esc(s) -> str:
    s = str(s)
    for a, b in (("\\", "\\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#")):
        s = s.replace(a, b)
    return s


def fmt(v, nd=3) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return f"{v:.{nd}f}"
    return esc(v)


def ltable(df: pd.DataFrame, name: str, caption: str, label: str, heads: dict | None = None, nd=3, align: str | None = None, size="\\footnotesize") -> None:
    heads = dict(heads or {})
    heads.update({c: c.replace("gamma_", "g_").replace("_real", "(real)").replace("_placebo", "(plac.)").replace("rand_mean", "rnd") for c in df.columns if str(c).startswith("gamma_") and c not in heads})
    if len(df.columns) > 9:
        size = "\\scriptsize"
    cols = list(df.columns)
    align = align or ("l" * sum(df[c].dtype == object for c in cols) + "r" * sum(df[c].dtype != object for c in cols))
    # keep text columns first as given: build spec by column dtype in order
    spec = "".join("r" if pd.api.types.is_numeric_dtype(df[c]) else "l" for c in cols)
    head = " & ".join(esc(heads.get(c, c)) for c in cols) + r" \\"
    lines = [f"{size}", r"\setlength{\tabcolsep}{3pt}", rf"\begin{{longtable}}{{{spec}}}", rf"\caption{{{caption}}}\label{{{label}}}\\", r"\toprule", head, r"\midrule", r"\endfirsthead",
             rf"\multicolumn{{{len(cols)}}}{{l}}{{\small\textit{{(continued)}}}}\\", r"\toprule", head, r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
    for _, r in df.iterrows():
        lines.append(" & ".join((str(int(r[c])) if c in ("layer","n","n_rows","cells","l0_variant_n") and isinstance(r[c],(float,np.floating)) and not np.isnan(r[c]) else fmt(r[c], nd)) for c in cols) + r" \\")
    lines += [r"\end{longtable}", r"\normalsize"]
    (OUT / f"tab_{name}.tex").write_text("\n".join(lines) + "\n")


def short_dict(s: str) -> str:
    s = str(s)
    m = re.match(r"L(\d+)_gs2_1b_all_L\d+_(\w+)_(\w+)", s)
    if m:
        return f"G3 {m.group(2)} {m.group(3)}"
    m = re.match(r"L(\d+)_(\w+)_l(\d+)", s)
    if m:
        return f"G2 {m.group(2)} l0={int(m.group(3))}"
    return s


# ---------------------------------------------------------------- A: atlas
t = pd.read_csv(T / "T01_atlas.csv")
g3 = t[t.model == "gemma3-1b"].pivot_table(index="layer", columns=["task", "dictionary"], values="capture")
g3.columns = [f"{ {'people_cities': 'PC', 'entity_track': 'OT', 'ioi_control': 'IOI'}[a]} {b.replace(' L0', '')}" for a, b in g3.columns]
g3 = g3[[c for c in ("PC small", "PC big", "OT small", "OT big", "IOI small", "IOI big") if c in g3.columns]].reset_index()
ltable(g3, "atlas_g3", "Capture of the rank-8 causal subspace through the SAE reconstruction, Gemma 3 1B, by layer (rows), task (PC people--cities, OT object tracking, IOI) and dictionary (small / big $L_0$). Mean over 3 DAS seeds; $n$ pairs per cell in Table~\\ref{tab:atlas_n}. Values above 1 are overshoot.", "tab:atlas_g3", nd=2)
g2 = t[t.model == "gemma2-2b"].pivot_table(index="layer", columns=["task", "dictionary"], values="capture")
nm = {"people_cities": "PC", "entity_track": "OT", "ioi_control": "IOI", "add_chain": "AC"}
g2.columns = [f"{nm[a]} {b}" for a, b in g2.columns]
order = [f"{k} {w}" for k in ("PC", "OT", "IOI", "AC") for w in ("16k", "65k")]
g2 = g2[[c for c in order if c in g2.columns]].reset_index()
ltable(g2, "atlas_g2", "Capture by layer, Gemma 2 2B (16k and 65k dictionaries; AC add-chain). Even layers only.", "tab:atlas_g2", nd=2)
n = t.groupby(["model", "task"]).agg(n_pairs=("n_pairs", "median"), min_pairs=("n_pairs", "min"), max_pairs=("n_pairs", "max"), cells=("capture", "size"), no_effect=("no_effect", "sum")).reset_index()
ltable(n, "atlas_n", "Pairs per cell and number of cells in the atlas (the no-effect gate removed none).", "tab:atlas_n", heads={"n_pairs": "median pairs"}, nd=0)

v = pd.read_csv(T / "T02_variance_decomposition.csv").rename(columns={"Unnamed: 0": "term"})
ltable(v, "variance", "Share of cell variance in capture explained by each factor (descriptive; df-adjusted $\\omega^2$ is smaller for layer: 0.48 Gemma 3, 0.39 Gemma 2).", "tab:variance", nd=3)
ltable(pd.read_csv(T / "T11_metric_vs_capture.csv"), "metrics", "Spearman correlation of label-free fidelity statistics with capture across depth (95\\% interval from a layer-block bootstrap; every interval spans 0 except splice/perturb, with 6--13 effective layers).", "tab:metrics", nd=2)

nz = pd.read_csv(T / "T10_noise_protocol.csv")
nz = nz.assign(d=nz.dict.map(short_dict), dce=nz.ce_splice - nz.ce_clean)[["d", "layer", "width", "l0_variant", "n_tokens", "ce_clean", "ce_splice", "dce", "recovered_mean", "fvu", "eps_over_x", "l0"]]
ltable(nz, "noise", "Cross-entropy cost of splicing the reconstruction (generic text, Gemma 3 dictionaries) and fidelity statistics ($\\Delta$CE = splice $-$ clean).", "tab:noise", heads={"d": "dictionary", "dce": "dCE", "recovered_mean": "CE rec."}, nd=3)
ltable(pd.read_csv(T / "T22_control_fidelity.csv").assign(dict=lambda d: d.dict.map(short_dict)), "ctrlfid", "Fidelity of the control dictionaries : CE increase, FVU, generic-text gain, $L_0$.", "tab:ctrlfid", nd=3)

# ---------------------------------------------------------------- B: ladder
l3 = pd.read_csv(T / "T03_ladder_cells.csv")
l3 = l3.assign(base=l3.base.map(short_dict))[["exp", "task", "layer", "base", "d_lin", "d_rlin", "d_linxh", "d_clin", "d_zlin", "d_slin", "d_thr0", "d_thr50", "d_thr75"]]
ltable(l3, "ladder", "The information ladder: change in capture relative to the dictionary alone for each readout (lin: ridge on $x$; rlin: random map; linxh: on the reconstruction; clin: on active codes; zlin: on all pre-activations, algebraically equal to lin; slin: sub-threshold positive pre-activations; thr$p$: threshold scaled to $p$\\%).", "tab:ladder", heads={"d_lin": "lin", "d_rlin": "rlin", "d_linxh": "linxh", "d_clin": "clin", "d_zlin": "zlin", "d_slin": "slin", "d_thr0": "thr0", "d_thr50": "thr50", "d_thr75": "thr75"}, nd=3)
a = pd.read_csv(T / "T04_repair_cells_batch5.csv")
agg = a[a.addon.isin(["lin", "rlin", "linxh", "clin", "zlin", "thr0", "thr50", "thr75"])].groupby("addon").dcapture.agg(["count", "mean", "min", "max"]).reset_index()
ltable(agg, "ladder_agg", "Change in capture by add-on over all cells of the earlier ladder runs.", "tab:ladder_agg", heads={"addon": "add-on", "count": "cells"}, nd=3)
b = pd.read_csv(T / "T03b_lin_pair_bootstrap.csv")
b = b[b.addon.notna() & (b.addon != "NONE")]
bagg = b.groupby("addon").agg(cells=("dcapture", "size"), mean_d=("dcapture", "mean"), ci_above_0=("dcap_lo", lambda s: int((s > 0).sum())), ci_above_015=("dcap_lo", lambda s: int((s > 0.15).sum()))).reset_index()
ltable(bagg, "pairboot", "Pair-bootstrap intervals for the change in capture, by add-on (T03b): number of cells whose 95\\% interval lies wholly above 0 / above 0.15.", "tab:pairboot", heads={"addon": "add-on", "mean_d": "mean change", "ci_above_0": "CI > 0", "ci_above_015": "CI > 0.15"}, nd=3)
for name, f, cap, lab in (("p62", "T18_final_ladder_P62.csv", "Readout ladder, Gemma 3 (P62): change in capture of every readout in one run.", "tab:p62"),
                          ("p63", "T18_final_ladder_P63.csv", "Readout ladder, Gemma 2 (P63).", "tab:p63")):
    d = pd.read_csv(T / f)
    d = d.assign(base=d.base.map(short_dict))[["task", "layer", "rank50", "d_lin", "d_rlin", "d_plin", "d_linr4", "d_linr16", "d_linr64", "d_linr256", "d_linxh", "d_clin", "d_slin"]]
    ltable(d, name, cap + " rank50: smallest tested rank recovering half of lin's gain; plin: lin's map applied to another row's difference; linr$k$: rank-$k$ truncation.", lab, heads={c: c.replace("d_", "") for c in d.columns}, nd=3)
o = pd.read_csv(T / "T05_oracle_kcurve_and_lin.csv")
ltable(o, "oracle", "Oracle rank curve: closure of the whole-residual gap and change in capture when the true error is projected on its top-$k$ variance subspace, against lin (k = 0 row).", "tab:oracle", heads={"closure_ref": "closure"}, nd=3)

# ---------------------------------------------------------------- C: characterisation
ltable(pd.read_csv(T / "T06_switch_decomposition_gemma3.csv"), "switch3", "Switch decomposition of the whole-residual reconstructed difference, Gemma 3 (gamma: regression gain of the reconstructed on the true difference; `both' latents active in A and B, `switch' latents on in exactly one, `nothr' the no-threshold counterfactual).", "tab:switch3", nd=3)
ltable(pd.read_csv(T / "T06b_switch_decomposition_gemma2.csv"), "switch2", "Switch decomposition, Gemma 2.", "tab:switch2", nd=3)
ltable(pd.read_csv(T / "T07_alignment_whole_gemma3.csv"), "align3", "Alignment of the whole reconstructed difference with the true one (gain, length ratio, cosine, optimal rescale), Gemma 3.", "tab:align3", nd=3)
ltable(pd.read_csv(T / "T07b_alignment_whole_gemma2.csv"), "align2", "Alignment, Gemma 2.", "tab:align2", nd=3)
cols = ["task", "layer", "capture", "gamma_whole", "gamma_U", "cos_U", "length_U", "atom_excess"]
ltable(pd.read_csv(T / "T08_along_U_gemma3.csv")[cols], "alongu3", "Along the causal subspace, Gemma 3 (span-pooled over all rows; context rows dominate, so cos$_U$ here overstates the answer-token alignment; see Table~\\ref{tab:rowgroups}).", "tab:alongu3", nd=3)
ltable(pd.read_csv(T / "T08b_along_U_gemma2_P42.csv")[cols], "alongu2", "Along the causal subspace, Gemma 2 (P42).", "tab:alongu2", nd=3)
rg = pd.read_csv(T / "T21_along_U_by_row_group_final.csv")
ltable(rg[["exp", "task", "layer", "group", "capture", "gamma_U", "cos_U", "length_U", "dx_energy_share", "n_rows"]], "rowgroups", "Along-$U$ statistics by row group (all rows / context rows / last row), repeated measurement. The answer token (last row) carries the dip.", "tab:rowgroups", heads={"dx_energy_share": "energy share"}, nd=3)
ltable(pd.read_csv(T / "T09_placebo_vs_real.csv"), "placebo", "Placebo (answer-irrelevant) pairs against real pairs: whole-difference gain per layer (the deficit is not specific to answer-relevant differences at 8 of 13 layers).", "tab:placebo", nd=3)
ltable(pd.read_csv(T / "T12_pair_level_shortfall.csv"), "pairs", "Pair-level shortfall: mean effects, correlation of features-only with full per pair, share of the shortfall carried by the worst 20\\% of pairs, share of pairs keeping $\\ge$70\\% of the effect.", "tab:pairs", nd=3)
p = pd.read_csv(T / "T13_pca_baseline_gemma3.csv")
ltable(p[["task", "layer", "estimator", "r", "capture", "full_nldr", "random_p95_full_nldr"]], "pca", "PCA-subspace baseline (Gemma 3): capture of a rank-$r$ variance subspace; not fidelity-matched.", "tab:pca", nd=3)

# ---------------------------------------------------------------- D: repairs that failed
tr = pd.read_csv(T / "T14_training_cells.csv")
tr = tr[["exp", "task", "layer", "addon", "kind", "dcapture", "ce_delta" if "ce_delta" in tr.columns else tr.columns[-1]]]
ltable(tr, "training", "Capture change for trained / fine-tuned dictionaries and for gains (scalar, per-axis `dgain', matrix `mgain'), dictionary fine-tuning runs (P40).", "tab:training", nd=3)
ltable(pd.read_csv(T / "T15_finetunes.csv"), "finetunes", "The 24 fine-tuning runs (KL+MSE, MSE-only, difference-aware loss): CE before and after.", "tab:finetunes", nd=3)
ce = pd.read_csv(T / "T17_ce_per_capture_gemma3_addons.csv").groupby("addon").agg(cells=("dcapture", "size"), mean_dcapture=("dcapture", "mean"), mean_dce=("d_ce", "mean"), mean_dfvu=("d_fvu", "mean")).reset_index()
ltable(ce, "ceper", "Capture gained against CE spent, by add-on (Gemma 3): lin buys capture at 4.4 per nat of CE against 0.3--2 for KL fine-tuning.", "tab:ceper", nd=4)

# ---------------------------------------------------------------- E: repeated measurement (scaling, estimators)
for name, f, cap in (("scal3", "T19_oracle_scaling_P60.csv", "Oracle rescaling along $U$, Gemma 3 (P60): capture of the features-only write-back with its $U$-component scaled by $s$ (rank-8 DAS only); $s^*$: interpolated scale restoring capture 1."),
                     ("scal2", "T19_oracle_scaling_P61.csv", "Oracle rescaling along $U$, Gemma 2 (P61).")):
    d = pd.read_csv(T / f)
    d = d.assign(sae=d.sae.map(short_dict))
    ltable(d[["task", "layer", "s100", "s125", "s150", "s200", "s300", "s_star", "lin_pred"]], name, cap, "tab:" + name, heads={"s100": "$s{=}1$"}, nd=3)
for name, f, cap in (("est3", "T20_estimators_P60.csv", "Capture under three direction estimators, Gemma 3 (rank-8 DAS, rank-1 DAS, rank-1 difference of means)."), ("est2", "T20_estimators_P61.csv", "Capture under three direction estimators, Gemma 2.")):
    d = pd.read_csv(T / f)
    ltable(d[["task", "layer", "das1", "das8", "diffmean"]], name, cap, "tab:" + name, nd=3)

# ---------------------------------------------------------------- F: batch 7
ar = pd.read_csv(B7 / "arms_cells.csv")
cols = ["model", "task", "layer", "n", "base", "lin", "isot", "iso", "slin", "mslin", "nrslin", "fslin", "hslin", "h2slin"]
ltable(ar[cols], "arms", "Pre-registered controls, capture of the features-only write-back at the natural step for every readout. isot: $\\alpha=\\mathrm{tr}(W_{\\texttt{lin}})/d$; iso: scalar ridge; mslin: mirror band; nrslin / fslin: near / far half of the sub-threshold band; hslin / h2slin: random half of the latents and its complement.", "tab:arms", heads={"nrslin": "near", "fslin": "far", "hslin": "half", "h2slin": "half'"}, nd=3)
ac = ar[["model", "task", "layer"] + [c for c in ar.columns if c.startswith("corr_")]]
ltable(ac, "armcorr", "Per-pair correlation of each readout's features-only write-back effect with the true write-back effect .", "tab:armcorr", heads={c: c.replace("corr_", "") for c in ac.columns}, nd=3)
fl = pd.read_csv(B7 / "arms_flips.csv")
ltable(fl, "armflips", "Flip capture of each readout at the natural step (share of pairs whose top-1 becomes the A answer, relative to the true write-back; true\\_flip: share flipped by the true write-back).", "tab:armflips", nd=2)
ti = pd.read_csv(B7 / "titration_cells.csv")
tcols = ["exp", "model", "task", "layer", "n", "cap_25", "cap_50", "cap_100", "cap_200", "cap_400", "cap_800", "cap_1000", "rise", "redundant"]
ltable(ti[tcols].sort_values(["exp", "task", "layer"]), "titration_all", "Pre-registered titration table: capture at steps $p/100\\in\\{.25,.5,1,2,4,8,10\\}$ of the natural difference (feat\\_A\\_tit\\_s$p$ against full\\_along\\_U\\_s$p$); rise = cap(4) $-$ cap(0.25). Values at $p\\ge4$ are off-distribution (the true write-back itself saturates or explodes) and above 1 are not interpretable. `redundant': the same quantity re-measured inside the ladder runs P64/P65.", "tab:titration_all", heads={c: c.replace("cap_", "p=") for c in tcols}, nd=2)
le = pd.read_csv(B7 / "titration_le2_cells.csv")
lcols = ["model", "task", "layer", "n", "cap_25", "cap_50", "cap_100", "cap_200", "rise2", "rise2_lo", "rise2_hi", "flip_100", "flip_200"]
ltable(le[lcols], "titration_le2", "Titration restricted to the monotone range $p\\le2$ (post hoc): capture at $p=\\frac14,\\frac12,1,2$, rise $=$ cap(2) $-$ cap($\\frac14$) with a pair-bootstrap 95\\% interval, and flip capture at $p=1,2$.", "tab:titration_le2", heads={"cap_25": "p=1/4", "cap_50": "p=1/2", "cap_100": "p=1", "cap_200": "p=2", "rise2": "rise", "rise2_lo": "lo", "rise2_hi": "hi", "flip_100": "flip p=1", "flip_200": "flip p=2"}, nd=2)

ts = []
for line in (B7 / "ts_log.txt").read_text().splitlines():
    m = re.match(r"(\S+): l0 ([\d.]+) sub_pos ([\d.]+) sub_ratio ([\d.]+) near_frac ([\d.]+) sub_energy ([\d.]+)", line.strip())
    if m:
        ts.append(dict(dictionary=short_dict(m.group(1)) + f" ({m.group(1).split('_')[0]})", l0=float(m.group(2)), sub_pos=float(m.group(3)), sub_ratio=float(m.group(4)), near_frac=float(m.group(5)), sub_energy=float(m.group(6))))
ltable(pd.DataFrame(ts), "thrstats", "Threshold statistics of the five dictionaries of the controls on generic text: mean active latents ($L_0$), mean latents with $0<z\\le\\theta$ (sub\\_pos), their ratio, share of those with $z>\\theta/2$ (near\\_frac), and the energy ratio of the hidden to the kept decode (sub\\_energy).", "tab:thrstats", nd=2)
lp = pd.read_csv(B7 / "ts11" / "locator_permutation.csv")
lp = lp.assign(model=lp.model.map({"g3": "Gemma 3", "g2": "Gemma 2"}))
ltable(lp, "locator", "Label-free dictionary statistics against the task-averaged deficit, per layer (26 Gemma 3 / 12 Gemma 2 layers): Spearman $\\rho$ raw and after removing a quadratic depth trend, with circular-shift permutation $p$-values (18 tests, unadjusted).", "tab:locator", heads={"rho_raw": "rho raw", "p_raw": "p raw", "rho_det": "rho detrended", "p_det": "p detrended"}, nd=2)
print("wrote", len(list(OUT.glob("tab_*.tex"))), "tables")
