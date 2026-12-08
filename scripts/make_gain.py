#!/usr/bin/env python
"""DEV: tables and verdicts of the batch-3 mechanism branch (branch batch3-mechanism; docs/NEXT_BATCH3_PLAN.md).

    python scripts/make_gain.py --runs results_server/pilot-x3-server/runs --out analysis/batch3_mechanism
    python scripts/make_gain.py --runs tests/_tiny_runs --out /tmp/gain --boot 20          # plumbing check

Reads P30 (position-resolved capture), P31 (gain add-ons), P33 (PCA baseline), the gain probes (runs/PG/*/gain_probe.csv; real pairs from the
P30 config, placebo pairs from P32) and the PF fidelity runs.
  G1  position resolved: capture of the along-U write-back on the final-token row vs the context rows, per layer and task (mean over the DAS seeds)
  G2  gain add-ons: capture and closure of the feature-only gap with gain / gaind vs the plain dictionary. Rule (written before the run):
        GO    at the dip layers (11-17) capture(add-on) >= 0.9 and >= base + 0.15 for >= 2 of the 3 tasks (per L0 width, per add-on)
        NO-GO capture(add-on) < 0.75 at >= 2 of the 3 tasks at the dip layers
        otherwise PARTIAL
  G3  placebo: gamma of the reconstruction on placebo differences (answer unchanged) vs on the real pairs. The deficit is GENERIC if the placebo
        gamma is within 0.07 of (or below) the real one, ANSWER-SPECIFIC if the placebo gamma exceeds the real one by more than 0.07.
  G4  PCA baseline: depth profile of capture at rank 64 / 256 vs the Gemma Scope base. The dip is a property of the residual stream (not of
        sparse dictionaries) if the PCA dip depth (mean of the edge layers 7, 22 minus mean of 13, 15, 17) is >= 0.1 and >= half the SAE's.
  G5  noise protocol (PF --protocol): ce_delta / perturb_delta (x + eta alone, norm matched) per layer; > 1 = the SAE error is worse than noise.
Every difference below the protocol noise (~0.1 in capture, catalogue S10) is a tie."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
import make_pilot as mp
import make_repair as mr

DIP = (11, 12, 13, 14, 15, 16, 17)
LAYERS_DGM = (11, 13, 15, 17)
EDGE = (7, 22)
MID = (13, 15, 17)
POS = ("feat_A_along_U", "feat_A_along_U_last", "feat_A_along_U_ctx")
FULLPOS = ("full_along_U", "full_along_U_last", "full_along_U_ctx")
TIE = 0.07


def das_ests(rec):
    return sorted(e for e in set(rec["pp"][rec["pp"].condition == "feat_A_along_U"].estimator) if e.startswith("das"))


def position_table(rec, n_boot):
    """Capture per row group. Position captures are ratios against the matching full_along_U_<group> write-back (a restricted full is the proper denominator)."""
    from harness.config import das_rank
    rows = []
    for meta, c in mp.cells(rec):
        for e in das_ests(rec):
            r = das_rank(e)
            row = {**meta, "estimator": e}
            for num, den, name in zip(POS, FULLPOS, ("all", "last", "ctx")):
                a, b = c.rows(num, e, r), c.rows(den, e, r)
                if len(a) and len(b):
                    pt, lo, hi = c.ratio(a, b, n_boot)
                    row.update({f"capture_{name}": pt, f"capture_{name}_lo": lo, f"capture_{name}_hi": hi, f"full_{name}": c.metric(b)})
            rows.append(row)
    return pd.DataFrame(rows)


def gain_go(t: pd.DataFrame, addon: str, width_col="sae"):
    """Pre-set rule on a cell table with columns task, layer, sae, addon, capture, base. -> {(base-dict family): verdict}. One verdict per (L0 width, add-on)."""
    out = {}
    d = t[t.layer.isin(DIP)]
    for fam in sorted({b.rsplit("_", 1)[-1] for b in d.base.unique()}):                # the L0 suffix: small / big
        base = d[(d.addon == "") & d.base.str.endswith("_" + fam)].set_index(["task", "layer"]).capture
        add = d[(d.addon == addon) & d.base.str.endswith("_" + fam)].set_index(["task", "layer"]).capture
        tasks = sorted({k[0] for k in add.index})
        win, fail = 0, 0
        for task in tasks:
            ls = [L for (tk, L) in add.index if tk == task and (task, L) in base.index and np.isfinite(add[(task, L)]) and np.isfinite(base[(task, L)])]
            if not ls:
                continue
            a = np.mean([add[(task, L)] for L in ls])
            b = np.mean([base[(task, L)] for L in ls])
            win += int(a >= 0.9 and a >= b + 0.15)
            fail += int(a < 0.75)
        out[fam] = ("GO" if win >= 2 else "NO-GO" if fail >= 2 else "PARTIAL") + f" ({win} of {len(tasks)} tasks reach the bar, {fail} below 0.75)"
    return out


def pca_dip(cap: pd.DataFrame, col="capture"):
    """cap: layer, capture (already averaged). Dip depth = mean(edge layers) - mean(mid layers)."""
    s = cap.groupby("layer")[col].mean()
    e = [s[L] for L in EDGE if L in s.index]
    m = [s[L] for L in MID if L in s.index]
    return float(np.mean(e) - np.mean(m)) if e and m else np.nan


def placebo_compare(real: pd.DataFrame, plc: pd.DataFrame):
    """Rows: (layer, dict, gamma_real, gamma_placebo, diff, verdict) on group 'all' for people-cities."""
    r = real[(real.group == "all") & (real.task == "people_cities")][["layer", "dict", "gamma_whole", "gamma_rand_mean"]]
    p = plc[(plc.group == "all")][["layer", "dict", "gamma_whole", "gamma_rand_mean"]]
    m = r.merge(p, on=["layer", "dict"], suffixes=("_real", "_placebo"))
    m["diff"] = m.gamma_whole_placebo - m.gamma_whole_real
    m["verdict"] = np.where(m["diff"] > TIE, "answer-specific", "generic")
    return m


def load_pg(root: Path):
    """{source config id: gain_probe table} from runs/PG/*/ (complete only; the latest per source config)."""
    out = {}
    for man in sorted(root.glob("PG/*/manifest.json"), key=lambda p: p.stat().st_mtime):
        m = json.loads(man.read_text())
        f = man.parent / "gain_probe.csv"
        if m.get("status") == "complete" and f.exists() and not m.get("smoke"):
            out[Path(m["config"]["source_config"]).stem] = pd.read_csv(f)
    return out


def l0_of(key: str) -> str:
    for t in ("small", "medium", "big"):
        if f"_{t}" in key:
            return t
    return "other"


def spearman(a, b):
    a, b = pd.Series(a).rank(), pd.Series(b).rank()
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else np.nan


def block_boot_rho(layers, a, b, n_boot=1000, block=3, seed=0):
    """Spearman(a, b) with a LAYER-BLOCK bootstrap CI (blocks of `block` consecutive layers are resampled: depth profiles are autocorrelated, the effective n is ~n/3)."""
    df = pd.DataFrame({"layer": layers, "a": a, "b": b}).dropna()
    if len(df) < 6:
        return (np.nan, np.nan, np.nan)
    rho = spearman(df.a, df.b)
    ls = sorted(df.layer.unique())
    blocks = [ls[i:i + block] for i in range(0, len(ls), block)]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        pick = [blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]
        d = pd.concat([df[df.layer.isin(b_)] for b_ in pick])
        r = spearman(d.a, d.b)
        if np.isfinite(r):
            out.append(r)
    return (rho, *(np.percentile(out, [2.5, 97.5]) if out else (np.nan, np.nan)))


METRICS = ("gamma_generic", "reldiff_generic", "fvu", "ce_delta", "eps_over_x", "splice_over_perturb", "gamma_generic_rand")


def metric_vs_capture(pf: pd.DataFrame, cap: pd.DataFrame, n_boot=1000):
    """pf: fidelity table (dict, layer, metrics); cap: per (layer, sae) capture. Joined on (layer, L0 variant); rows = (metric, n, rho, lo, hi)."""
    p = pf.assign(l0v=[l0_of(k) for k in pf["dict"]])
    c = cap.assign(l0v=[l0_of(k) for k in cap.sae]).groupby(["layer", "l0v"]).capture.mean().reset_index()
    j = p.merge(c, on=["layer", "l0v"])
    rows = []
    for m in METRICS:
        if m in j and j[m].notna().sum() >= 6:
            rho, lo, hi = block_boot_rho(j.layer, j[m], j.capture, n_boot)
            rows.append({"metric": m, "n": int(j[m].notna().sum()), "rho": rho, "lo": lo, "hi": hi})
    return pd.DataFrame(rows), j


def alignment(pg: pd.DataFrame) -> pd.DataFrame:
    """From a gain-probe table (group all): gamma = <dxh, dx>/|dx|^2 splits into the LENGTH ratio |dxh|^2/|dx|^2 = rel^2 - 1 + 2 gamma and the COSINE
    cos = gamma / sqrt(length ratio); gopt = <dxh, dx>/|dxh|^2 is the best scalar multiple of the reconstructed difference (> 1: too short, < 1: too long)."""
    d = pg[pg.group == "all"].copy()
    d["length_ratio"] = d.rel_dx_err ** 2 - 1 + 2 * d.gamma_whole
    d["cos"] = d.gamma_whole / np.sqrt(d.length_ratio.clip(lower=1e-9))
    d["gopt"] = d.gamma_whole / d.length_ratio.clip(lower=1e-9)
    return d.groupby("layer")[["gamma_whole", "length_ratio", "cos", "gopt"]].mean()


def along_u(pg: pd.DataFrame, cap: pd.DataFrame, n_boot: int = 1000):
    """The subspace-resolved mechanism table. pg: gain-probe table with gamma_U / cos_U / length_U / atom_* (base cells, group all); cap: task, layer, capture.
    Returns (per (task, layer) table, correlations): Spearman of capture with gamma_U, cos_U and the sparse-expressibility excess (atom_r2_k5 - atom_r2_rand_k5)
    per task and pooled (layer-block bootstrap CIs). A causal direction that is not sparsely expressible (low excess) or whose reconstructed difference is
    misaligned (low cos_U) should coincide with low capture."""
    d = pg[(pg.group == "all") & ~pg["dict"].astype(str).str.contains("__")].copy()
    if "gamma_U" not in d or d.gamma_U.notna().sum() == 0:
        return pd.DataFrame(), pd.DataFrame()
    d["atom_excess"] = d.atom_r2_k5 - d.atom_r2_rand_k5
    j = d.merge(cap, on=["task", "layer"])
    rows = []
    for name, g in list(j.groupby("task")) + [("pooled", j)]:
        for col in ("gamma_U", "cos_U", "length_U", "atom_excess", "atom_r2_k5", "gamma_whole"):
            if col in g and g[col].notna().sum() >= 6:
                rho, lo, hi = block_boot_rho(g.layer, g[col], g.capture, n_boot)
                rows.append({"task": name, "metric": col, "n": int(g[col].notna().sum()), "rho": rho, "lo": lo, "hi": hi})
    keep = ["task", "layer", "capture", "gamma_whole", "gamma_U", "cos_U", "length_U", "atom_r2_k1", "atom_r2_k5", "atom_r2_k20", "atom_r2_rand_k5", "atom_excess", "atom_top1_cos"]
    return j[[c for c in keep if c in j]].sort_values(["task", "layer"]), pd.DataFrame(rows)


SCALES = (100, 125, 150, 200, 300)


def scale_table(rec, n_boot: int = 100):
    """Capture of the along-U write-back with the reconstructed difference scaled by s / 100 (oracle; rank-8 DAS, mean over seeds), per (task, layer, dictionary, add-on)."""
    conds = ("feat_A_along_U",) + tuple(f"feat_A_along_U_s{s}" for s in SCALES[1:])
    cap = mp.capture_table(rec, das_ests(rec), conds, n_boot)
    cols = {c: f"s{100 if c == 'feat_A_along_U' else int(c.rsplit('_s', 1)[1])}" for c in conds}
    keep = ["task", "layer", "sae"] + [f"capture_{c}" for c in conds if f"capture_{c}" in cap]
    t = cap[keep].groupby(["task", "layer", "sae"]).mean().reset_index().rename(columns={f"capture_{c}": cols[c] for c in conds})
    t["best"] = t[[f"s{s}" for s in SCALES if f"s{s}" in t]].max(axis=1)
    t["restored"] = t["best"] >= 0.9
    return t


def attenuation_verdict(t: pd.DataFrame, layers=DIP):
    """Pre-set rule (docs/NEXT_BATCH6_PLAN.md): at the plain-dictionary cells of the dip layers, the deficit is ATTENUATION along U if the best scaled capture reaches >= 0.9 in >= 2 of 3 tasks
    AND scaling raises capture by >= 0.15 over s100; it is NOT attenuation if the best scaled capture stays below 0.75 in >= 2 tasks."""
    b = t[~t.sae.str.contains("__") & t.layer.isin(layers)]
    out = {}
    for task, g in b.groupby("task"):
        out[task] = (float(g.best.mean()), float(g.s100.mean()))
    win = sum(1 for v in out.values() if v[0] >= 0.9 and v[0] - v[1] >= 0.15)
    fail = sum(1 for v in out.values() if v[0] < 0.75)
    return ("ATTENUATION" if win >= 2 else "NOT ATTENUATION" if fail >= 2 else "PARTIAL"), out


def estimator_table(rec, n_boot: int = 100):
    """Capture of feat_A_along_U per direction estimator (rank-8 DAS seeds, rank-1 DAS, rank-1 difference of means): is the capture pattern an artefact of DAS?"""
    ests = sorted(set(rec["pp"][rec["pp"].condition == "feat_A_along_U"].estimator) - {"random"})
    cap = mp.capture_table(rec, ests, ("feat_A_along_U",), n_boot)
    cap["family"] = [("diffmean" if e == "diffmean" else "das" + str(r)) for e, r in zip(cap.estimator, cap.r)]
    return cap.groupby(["task", "layer", "sae", "family"]).capture_feat_A_along_U.mean().unstack("family").reset_index()


def md(df, digits=2):
    return ["```", *df.round(digits).to_string().splitlines(), "```", ""]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default="analysis/batch3_mechanism")
    ap.add_argument("--boot", type=int, default=200)
    a = ap.parse_args()
    root = Path(a.runs)
    runs = mp.load_runs(root)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pf = {}
    for rec in runs.get("PF", []):
        f = rec["dir"] / "fidelity.csv"
        if f.exists():
            cid = rec["manifest"]["config"].get("identity", {}).get("config")
            pf[cid] = pd.concat([pf[cid], pd.read_csv(f)]) if cid in pf else pd.read_csv(f)
    rep = ["# Batch-3 mechanism (exploratory, post hoc; scripts/make_gain.py)", ""]
    sae_cap = None
    for key in ("P60", "P61"):
        try:
            if key in runs:
                et = estimator_table(runs[key], a.boot)
                et.to_csv(out / f"G12_estimators_{key}.csv", index=False)
                rep += [f"## G12 capture by direction estimator ({key})", "", *md(et.set_index(["task", "layer", "sae"])), ""]
                st = scale_table(runs[key], a.boot)
                st.to_csv(out / f"G11_attenuation_{key}.csv", index=False)
                lay = DIP if key == "P60" else (12, 18, 24)
                v, per = attenuation_verdict(st, lay)
                rep += [f"## G11 oracle scaling of the along-U write-back ({key}): capture at scale 1 / 1.25 / 1.5 / 2 / 3", "", *md(st.set_index(["task", "layer", "sae"])),
                        f"- **verdict** (layers {lay}, plain dictionaries): {v}; per task (best scaled capture, plain capture): " + ", ".join(f"{k} {a_:.2f} / {b_:.2f}" for k, (a_, b_) in per.items()), ""]
        except Exception as ex:  # noqa: BLE001
            rep += [f"## G11 {key} failed ({type(ex).__name__}: {ex})", ""]
    try:
        if "P30" in runs:
            t = position_table(runs["P30"], a.boot)
            t.to_csv(out / "G1_position_capture.csv", index=False)
            g = t.groupby(["task", "layer"])[[c for c in t if c.startswith("capture_") and not c.endswith(("_lo", "_hi"))]].mean()
            sae_cap = t.groupby("layer").capture_all.mean().reset_index().rename(columns={"capture_all": "capture"}) if "capture_all" in t else None
            rep += ["## G1 position-resolved capture (Gemma 3 1B, small L0)", "", *(md(g.unstack("task")) if len(g) else ["no rows"])]
        else:
            rep += ["## G1: no complete P30 run", ""]
    except Exception as ex:  # noqa: BLE001
        rep += [f"## G1 failed ({type(ex).__name__}: {ex})", ""]
    try:
        if "P31" in runs:
            t = mr.cell_rows(runs["P31"], a.boot, "P31")
            t = mr.join_fidelity(t, pf.get("P31"))
            t.to_csv(out / "G2_gain_cells.csv", index=False)
            rep += ["## G2 scalar-gain add-ons (Gemma 3 1B)", ""]
            for ad in ("gain", "gaind"):
                for fam, v in gain_go(t, ad).items():
                    rep.append(f"- **{ad}, {fam} L0**: {v}")
            rep.append("")
            piv = t.assign(kind2=np.where(t.addon == "", "base", t.addon)).pivot_table(index=["task", "layer"], columns=["kind2", t.base.str.rsplit("_", n=1).str[-1]],
                                                                                    values="capture")
            rep += ["capture by add-on and L0:", *md(piv)]
            sm = t[t.base.str.endswith("small") & t.addon.isin(["", "gain", "dgain", "mgain"]) & t.layer.isin(LAYERS_DGM)]
            if sm.addon.isin(["dgain", "mgain"]).any():
                cp = sm.groupby("addon").capture.mean()
                base_, g_, dg_, mg_ = (cp.get(k, np.nan) for k in ("", "gain", "dgain", "mgain"))
                v = "the scalar suffices" if max(dg_ - g_, mg_ - g_) <= 0.05 else "structure beyond a scalar helps (per-axis / matrix gain adds > 0.05)"
                rep += [f"- **G7 structure of the correction** (layers {LAYERS_DGM}, small L0, mean capture): base {base_:.2f}, gain {g_:.2f}, dgain {dg_:.2f}, mgain {mg_:.2f} -> {v}", ""]
            if "d_ce_delta" in t:
                rep += ["CE cost of the add-on (d_ce_delta, held-out text; < 0 = lowers the splice cost):", *md(t[t.addon != ""].groupby(["addon"]).d_ce_delta.describe()[["mean", "min", "max"]])]
        else:
            rep += ["## G2: no complete P31 run", ""]
    except Exception as ex:  # noqa: BLE001
        rep += [f"## G2 failed ({type(ex).__name__}: {ex})", ""]
    try:
        if "P35" in runs:
            t35 = mr.cell_rows(runs["P35"], a.boot, "P35")
            t35.to_csv(out / "G2b_gain_cells_P35.csv", index=False)
            parts = [t35] + ([mr.cell_rows(runs["P31"], a.boot, "P31")] if "P31" in runs else [])
            allc = pd.concat(parts)
            allc = allc[allc.base.str.endswith("small") & allc.addon.isin(["", "gain"])]
            curve = allc.assign(v=np.where(allc.addon == "", "base", "gain")).pivot_table(index="layer", columns="v", values="capture", aggfunc="mean")
            curve["delta"] = curve.get("gain", np.nan) - curve.get("base", np.nan)
            curve.to_csv(out / "G2b_capture_curve_with_gain.csv")
            rep += ["## G2b capture with and without the scalar gain over the whole depth (small L0, mean over tasks; P31 + P35)", "", *md(curve)]
    except Exception as ex:  # noqa: BLE001
        rep += [f"## G2b failed ({type(ex).__name__}: {ex})", ""]
    try:
        pg = load_pg(root)
        for key in ("P30", "P35", "P42"):
            if key in pg and "rel_dx_err" in pg[key]:
                al = alignment(pg[key])
                al.to_csv(out / f"G9_alignment_{key}.csv")
                rep += [f"## G9 length vs direction of the reconstructed difference ({key}): gamma = cos x length; gopt < 1 = the reconstructed difference is already too LONG", "", *md(al), ""]
            if key in pg and "gamma_switch" in pg[key]:
                sw = pg[key][pg[key].group == "all"].groupby("layer")[["gamma_whole", "gamma_both", "gamma_switch", "gamma_nothr", "n_both", "n_switch",
                                                                       "switch_energy_share"]].mean()
                sw.to_csv(out / f"G6_switch_{key}.csv")
                dz = sw[sw.index.isin(DIP)]
                share = float(((dz.gamma_nothr - dz.gamma_whole) / (1 - dz.gamma_whole).clip(lower=0.02)).mean()) if len(dz) else np.nan
                rep += [f"## G6 where the reconstruction loses the size of a difference ({key}; gamma = <dxh, dx>/|dx|^2, mean over tasks)", "", *md(sw),
                        f"- dead-zone share at the dip layers: removing the JumpReLU threshold recovers {share:.2f} of the missing gain -> "
                        + ("the DEAD ZONE (thresholding) drives the deficit" if share >= 0.5 else "shrinkage of active magnitudes / feature splitting, not the threshold"), ""]
        for key, cfgname in (("P30", "P30"), ("P50", "P50"), ("P51", "P51"), ("P42", "P42")):
            if key in pg and "gamma_U" in pg[key] and cfgname in runs:
                try:
                    capc = position_table(runs[cfgname], 1).rename(columns={"capture_all": "capture"}) if cfgname in ("P30", "P42") else \
                        mr.cell_rows(runs[cfgname], 1, cfgname).query("addon == ''")
                    capc = capc.groupby(["task", "layer"]).capture.mean().reset_index()
                    tab, cor = along_u(pg[key], capc, a.boot * 5)
                    if len(tab):
                        tab.to_csv(out / f"G10_along_U_{key}.csv", index=False)
                        cor.to_csv(out / f"G10_along_U_correlations_{key}.csv", index=False)
                        rep += [f"## G10 along the task subspace ({key}): gain / cosine of the reconstructed difference and sparse expressibility of the DAS directions vs capture", "",
                                *md(tab.set_index(["task", "layer"])), "Spearman with capture (3-layer-block bootstrap):", *md(cor.set_index(["task", "metric"]))]
                except Exception as ex:  # noqa: BLE001
                    rep += [f"## G10 {key} failed ({type(ex).__name__}: {ex})", ""]
        if "P30" in pg and "P32" in pg:
            m = placebo_compare(pg["P30"], pg["P32"])
            m.to_csv(out / "G3_placebo_gain.csv", index=False)
            rep += ["## G3 gain on real vs placebo differences (people-cities, all rows)", "", *md(m.set_index(["layer", "dict"])[
                ["gamma_whole_real", "gamma_whole_placebo", "diff", "gamma_rand_mean_real", "gamma_rand_mean_placebo", "verdict"]]),
                f"{(m.verdict == 'generic').sum()} of {len(m)} cells generic (the placebo gain is within {TIE} of, or below, the real one)", ""]
        else:
            rep += ["## G3: gain probes missing (need PG runs of P30 and P32)", ""]
    except Exception as ex:  # noqa: BLE001
        rep += [f"## G3 failed ({type(ex).__name__}: {ex})", ""]
    try:
        if "P33" in runs:
            from harness.config import das_rank  # noqa: F401
            cap = mp.capture_table(runs["P33"], das_ests(runs["P33"]), ("feat_A_along_U",), a.boot)
            cap["rank"] = cap.sae.str.extract(r"_r(\d+)")[0].astype(float)
            cap = cap.rename(columns={"capture_feat_A_along_U": "capture"})
            cap.to_csv(out / "G4_pca_capture.csv", index=False)
            rep += ["## G4 PCA baseline", ""]
            piv = cap.pivot_table(index=["task", "layer"], columns="rank", values="capture")
            rep += md(piv)
            sae_dip = pca_dip(sae_cap) if sae_cap is not None else np.nan
            for r_, g in cap.groupby("rank"):
                d = pca_dip(g)
                ok = np.isfinite(d) and d >= 0.1 and (not np.isfinite(sae_dip) or d >= 0.5 * sae_dip)
                rep.append(f"- rank {int(r_)}: dip depth {d:.2f} (SAE {sae_dip:.2f}) -> {'the dip is a property of the residual stream' if ok else 'no PCA dip: the dip needs the sparse dictionary'}")
            rep.append("")
        else:
            rep += ["## G4: no complete P33 run", ""]
    except Exception as ex:  # noqa: BLE001
        rep += [f"## G4 failed ({type(ex).__name__}: {ex})", ""]
    try:
        fcols = [f for f in pf.values() if f is not None and "gamma_generic" in f]
        if fcols and sae_cap is not None and "P30" in runs:
            capc = position_table(runs["P30"], 1).rename(columns={"capture_all": "capture"})[["layer", "sae", "capture"]]
            allpf = pd.concat(fcols)
            res, j = metric_vs_capture(allpf, capc, a.boot * 5)
            res.to_csv(out / "G8_metric_vs_capture.csv", index=False)
            rep += ["## G8 which fidelity metric predicts capture across depth? (Spearman over (layer, L0) with a 3-layer-block bootstrap CI)", "", *md(res.set_index("metric")),
                    "- the difference fidelity (gamma_generic: a label-free gain measured on held-out generic one-token-substitution pairs) is a **predictor** if its CI excludes 0 and "
                    "|rho| beats FVU / CE delta by >= 0.2", ""]
    except Exception as ex:  # noqa: BLE001
        rep += [f"## G8 failed ({type(ex).__name__}: {ex})", ""]
    if pf.get("P30") is not None and "perturb_delta" in pf["P30"]:
        f = pf["P30"].copy()
        f["ce_over_noise"] = f.ce_delta / f.perturb_delta
        f.to_csv(out / "G5_noise_protocol.csv", index=False)
        cols = [c for c in ("ce_delta", "perturb_delta", "ce_over_noise", "shuffle_delta", "perturb_half_delta", "perturb_double_delta") if c in f]
        rep += ["## G5 noise protocol (Gemma 3 1B, small L0; ce_over_noise > 1 = the error is worse than norm-matched noise)", "", *md(f.set_index("dict")[cols])]
    (out / "MECHANISM.md").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
