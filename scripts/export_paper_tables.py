#!/usr/bin/env python
"""DEV: assemble the curated, paper-facing tables (paper_artifacts/tables/*.csv) from the analysis directories and the raw run results.

    python scripts/export_paper_tables.py --res <dir with x3 / x4 / x5n / x6b / x7 / x8b result extracts> --out paper_artifacts/tables

Most tables are concatenations of the per-batch analysis CSVs already in the repo (analysis/*); three need the raw runs: the last-row along-U statistics, the CE-per-capture
comparison (PF fidelity of the add-on dictionaries) and the variance decomposition. Figures are drawn from these tables only (scripts/make_figures.py)."""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
import make_gain as G
import make_pilot as mp
import make_repair as mr
from harness.profile import REPO_ROOT

A = REPO_ROOT / "analysis"


def read(p, **kw):
    return pd.read_csv(A / p, **kw)


def runs_root(res: Path, name: str) -> Path:
    return next(p for p in sorted((res / name / "results_server").glob("pilot-x*/runs")))


def variance_decomposition(cells: pd.DataFrame, l0col: str):
    d = cells[(cells.no_effect == 0)].copy()
    y = d.capture.clip(-0.5, 1.5)
    out = {}

    def r2(cols):
        X = pd.get_dummies(d[cols].astype(str), drop_first=True).astype(float)
        X.insert(0, "c", 1.0)
        b, *_ = np.linalg.lstsq(X.values, y.values, rcond=None)
        return 1 - (y.values - X.values @ b).var() / y.var()
    d["lt"] = d.layer.astype(str) + "_" + d.task
    for name, cols in (("layer", ["layer"]), ("task", ["task"]), (l0col, [l0col]), ("layer+task", ["layer", "task"]), ("layer x task", ["lt"])):
        out[name] = r2(cols)
    return pd.Series(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--out", default="paper_artifacts/tables")
    a = ap.parse_args()
    res, out = Path(a.res), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # ---- atlas
    p20 = read("batch2_atlas/atlas_cells.csv")
    p20 = p20[p20.exp == "P20"].assign(model="gemma3-1b", dictionary=lambda d: np.where(d.sae.str.contains("_big"), "big L0", "small L0"))
    p21 = read("batch4_atlas2/atlas_cells.csv")
    p21 = p21[p21.exp == "P21"].assign(model="gemma2-2b", dictionary=lambda d: np.where(d.sae.str.contains("65k"), "65k", "16k"))
    cols = ["model", "task", "layer", "dictionary", "capture", "capture_sd", "gap_feat_A_errB_nldr", "full_nldr", "no_effect", "n_pairs"]
    pd.concat([p20[cols], p21[cols]]).to_csv(out / "T01_atlas.csv", index=False)
    pd.concat([variance_decomposition(p20, "dictionary").rename("gemma3-1b (P20)"), variance_decomposition(p21, "dictionary").rename("gemma2-2b (P21)")], axis=1).to_csv(out / "T02_variance_decomposition.csv")
    # ---- ladder
    lad = []
    for exp, d in (("P50", "batch5_g3"), ("P53", "batch5_g3"), ("P51", "batch5_g2"), ("P52", "batch5_g2"), ("P54", "batch5_g2")):
        lad.append(read(f"{d}/ladder_{exp}.csv").assign(exp=exp))
    lad = pd.concat(lad)
    lad.to_csv(out / "T03_ladder_cells.csv", index=False)
    boot = Path(a.res).parent / "stats" / "boot_capture.csv"
    if boot.exists():
        pd.read_csv(boot).to_csv(out / "T03b_lin_pair_bootstrap.csv", index=False)
    cells = pd.concat([read(f"{d}/repair_cells_{e}.csv").assign(exp=e) for e, d in (("P50", "batch5_g3"), ("P51", "batch5_g2"), ("P52", "batch5_g2"), ("P54", "batch5_g2"), ("P53", "batch5_g3"))])
    cells.to_csv(out / "T04_repair_cells_batch5.csv", index=False)
    # ---- oracle k-curve (P34 Gemma 3, P36 Gemma 2)
    ok = []
    for e, m in (("P34", "gemma3-1b"), ("P36", "gemma2-2b")):
        t = read(f"batch3_repair2/repair_cells_{e}.csv")
        t = t[(t.oracle & (t.kind == "var")) | t.addon.isin(["lin"])]
        ok.append(t.assign(model=m, exp=e, rung=np.where(t.oracle, "oracle var k=" + t.k.astype(str), t.addon))[["model", "exp", "task", "layer", "rung", "k", "closure_ref", "dcapture", "capture"]])
    pd.concat(ok).to_csv(out / "T05_oracle_kcurve_and_lin.csv", index=False)
    # ---- mechanism tables copied
    for src, dst in (("batch3_mechanism/G6_switch_P35.csv", "T06_switch_decomposition_gemma3.csv"), ("batch4_atlas2/G6_switch_P42.csv", "T06b_switch_decomposition_gemma2.csv"),
                     ("batch4_atlas2/G9_alignment_P30.csv", "T07_alignment_whole_gemma3.csv"), ("batch4_atlas2/G9_alignment_P42.csv", "T07b_alignment_whole_gemma2.csv"),
                     ("batch5_g3/G10_along_U_P50.csv", "T08_along_U_gemma3.csv"), ("batch4_atlas2/G10_along_U_P42.csv", "T08b_along_U_gemma2_P42.csv"), ("batch5_g2/G10_along_U_P51.csv", "T08c_along_U_gemma2_P51.csv"),
                     ("batch3_mechanism/G3_placebo_gain.csv", "T09_placebo_vs_real.csv"), ("batch3_mechanism/G5_noise_protocol.csv", "T10_noise_protocol.csv"),
                     ("batch3_mechanism/G8_metric_vs_capture.csv", "T11_metric_vs_capture.csv"), ("batch3_mechanism/pair_level_shortfall.csv", "T12_pair_level_shortfall.csv"),
                     ("batch3_mechanism/G4_pca_capture.csv", "T13_pca_baseline_gemma3.csv"), ("batch4_train/T_cells.csv", "T14_training_cells.csv"), ("batch4_partial/finetunes.csv", "T15_finetunes.csv")):
        read(src).to_csv(out / dst, index=False)
    # ---- raw-run tables: last-row along-U (P50) and CE per capture
    R7 = runs_root(res, "x7")
    pg = G.load_pg(R7)["P50"]
    runs = mp.load_runs(R7)
    t50 = mr.cell_rows(runs["P50"], 1, "P50")
    cap = t50[t50.addon == ""].groupby(["task", "layer"]).capture.mean().reset_index()
    base = pg[~pg["dict"].astype(str).str.contains("__")]
    keep = ["task", "layer", "group", "gamma_whole", "gamma_U", "cos_U", "length_U", "dx_energy_share", "n_rows"]
    base[keep].merge(cap, on=["task", "layer"]).to_csv(out / "T16_along_U_by_row_group_gemma3.csv", index=False)
    pf = []
    for f in glob.glob(str(R7 / "PF" / "*" / "fidelity.csv")):
        if json.load(open(f.replace("fidelity.csv", "manifest.json")))["config"]["identity"]["config"] == "P50":
            pf.append(pd.read_csv(f))
    pf = pd.concat(pf).drop_duplicates("dict")
    pf["base"] = pf["dict"].str.replace(r"__.*$", "", regex=True)
    pf["addon"] = pf["dict"].str.extract(r"__(.*)$")[0].fillna("")
    b = pf[pf.addon == ""].set_index("base")
    pf["d_ce"] = pf.ce_delta - pf.base.map(b.ce_delta)
    pf["d_fvu"] = pf.fvu - pf.base.map(b.fvu)
    m = t50[t50.addon != ""].merge(pf[["base", "addon", "d_ce", "d_fvu", "gamma_generic"]], on=["base", "addon"], how="left")
    m[["task", "layer", "addon", "dcapture", "closure_ref", "d_ce", "d_fvu", "gamma_generic"]].to_csv(out / "T17_ce_per_capture_gemma3_addons.csv", index=False)
    # ---- final box (batch 6): ladder with controls, oracle scaling, estimators, last-row statistics, control fidelity
    for exp in ("P62", "P63"):
        read(f"batch6_final/ladder_{exp}.csv").assign(exp=exp).to_csv(out / f"T18_final_ladder_{exp}.csv", index=False)
    for exp in ("P60", "P61"):
        read(f"batch6_final/G11b_sstar_{exp}.csv").assign(exp=exp).to_csv(out / f"T19_oracle_scaling_{exp}.csv", index=False)
        read(f"batch6_final/G12_estimators_{exp}.csv").assign(exp=exp).to_csv(out / f"T20_estimators_{exp}.csv", index=False)
    R9 = runs_root(res, "x9")
    pg9 = G.load_pg(R9)
    runs9 = mp.load_runs(R9)
    rows = []
    for key in ("P60", "P61"):
        t9 = mr.cell_rows(runs9[key], 1, key).groupby(["task", "layer"]).capture.mean().reset_index()
        d9 = pg9[key]
        d9 = d9[~d9["dict"].astype(str).str.contains("__")]
        rows.append(d9[keep].merge(t9, on=["task", "layer"]).assign(exp=key))
    pd.concat(rows).to_csv(out / "T21_along_U_by_row_group_final.csv", index=False)
    pfr = []
    for f in glob.glob(str(R9 / "PF" / "*" / "fidelity.csv")):
        c9 = json.load(open(f.replace("fidelity.csv", "manifest.json")))["config"]["identity"]["config"]
        if c9 in ("P62", "P63"):
            pfr.append(pd.read_csv(f).assign(exp=c9))
    pfr = pd.concat(pfr).drop_duplicates("dict")
    pfr["addon"] = pfr["dict"].str.extract(r"__(.*)$")[0].fillna("base")
    pfr[["exp", "dict", "layer", "addon", "ce_delta", "fvu", "gamma_generic", "l0"]].to_csv(out / "T22_control_fidelity.csv", index=False)
    print("tables:", sorted(p.name for p in out.glob("*.csv")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
