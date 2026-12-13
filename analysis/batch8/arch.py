#!/usr/bin/env python
"""Batch 8 (architecture box) analysis from the per-pair data: capture, titration rise and repair per SAEBench architecture x L0 (Gemma 2 2B L12 16k).
usage: python arch.py <runs dir with P70/ P71/ PF/> <out dir>        Pre-set readings: docs/NEXT_BATCH8_PLAN.md (A-E)."""
import sys, glob, re
import numpy as np, pandas as pd
R, OUT = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(0)

def load(exp):
    f = glob.glob(f"{R}/{exp}/*/per_pair.parquet")[0]
    d = pd.read_parquet(f, columns=["pair_id", "task", "sae", "condition", "estimator", "logit_A", "logit_B", "f_pilot"])
    d = d[d.f_pilot.astype(bool)].copy(); d["D"] = d.logit_A - d.logit_B
    return d

def eff(g, cond, ids, cb):
    x = g[(g.condition == cond) & g.estimator.str.startswith("das8")]
    if x.empty: return None
    return x.groupby(["estimator", "pair_id"]).D.mean().unstack(0).reindex(ids).sub(cb, axis=0).mean(1).values

def arch_of(s):
    m = re.match(r"L12_sb_(.+?)_16k_L12_l0(\d+)(?:__(\w+))?$", s)
    if m: return m.group(1), int(m.group(2)), m.group(3) or ""
    m = re.match(r"L12_16k_l0(\d+)(?:__(\w+))?$", s)
    return "gemmascope_jumprelu", int(m.group(1)), m.group(2) or ""

PS = {"": 100, "s25": 25, "s50": 50, "s200": 200}
def cell_rows(d, tits):
    rows = []
    for (sae, task), g in d.groupby(["sae", "task"]):
        cb = g[g.condition == "clean_B"].drop_duplicates("pair_id").set_index("pair_id").D
        ids = cb.index; cbv = cb.values
        out = {}
        for p, ft, tt in tits:
            ef, et = eff(g, ft, ids, cbv), eff(g, tt, ids, cbv)
            if ef is None or et is None: continue
            out[p] = (ef, et)
        rows.append((sae, task, out))
    return rows

def ci_cap(ef, et, B=500):
    n = len(ef); ok = np.isfinite(ef) & np.isfinite(et); ef, et = ef[ok], et[ok]; n = len(ef)
    idx = rng.integers(0, n, (B, n))
    r = ef[idx].mean(1) / et[idx].mean(1)
    return ef.mean() / et.mean(), np.percentile(r, 2.5), np.percentile(r, 97.5), n

# ---------------- P70: capture and titration
d = load("P70")
tits = [(25, "feat_A_tit_s25", "full_along_U_s25"), (50, "feat_A_tit_s50", "full_along_U_s50"), (100, "feat_A_along_U", "full_along_U"), (200, "feat_A_tit_s200", "full_along_U_s200")]
recs = []
for sae, task, out in cell_rows(d, tits):
    a, l0, _ = arch_of(sae)
    r = dict(sae=sae, arch=a, l0_nom=l0, task=task)
    for p, (ef, et) in out.items():
        c, lo, hi, n = ci_cap(ef, et); r[f"cap{p}"] = c; r[f"cap{p}_lo"] = lo; r[f"cap{p}_hi"] = hi; r[f"E_true{p}"] = np.nanmean(et); r["n"] = n
    recs.append(r)
C = pd.DataFrame(recs); C.to_csv(f"{OUT}/arch_cells.csv", index=False)
pd.set_option("display.width", 250)
A = C.groupby(["arch", "l0_nom", "sae"], as_index=False)[["cap25", "cap50", "cap100", "cap200"]].mean()
A["rise_2_vs_quarter"] = A.cap200 - A.cap25
A = A.sort_values(["arch", "l0_nom"])
# realised L0 / FVU from fidelity
fid = []
for f in glob.glob(f"{R}/PF/*/fidelity.csv"):
    t = pd.read_csv(f)
    if t.dict.astype(str).str.contains("sb_|l082").any() or (t.layer == 12).any(): fid.append(t)
if fid:
    F = pd.concat(fid); F = F[F.layer == 12]; F.to_csv(f"{OUT}/arch_fidelity.csv", index=False)
    print(F[["dict", "fvu", "l0", "recovered_mean", "ce_delta"]].round(3).to_string(index=False))
A.to_csv(f"{OUT}/arch_summary.csv", index=False)
print("\ntask-mean capture by dictionary (natural step = cap100) and titration"); print(A.round(3).to_string(index=False))
print("\nper task capture at the natural step"); print(C.pivot_table(index=["arch", "l0_nom"], columns="task", values="cap100").round(3).to_string())

# ---------------- P71: ladder
d1 = load("P71")
recs = []
for (sae, task), g in d1.groupby(["sae", "task"]):
    pass
base = {}; rows = []
for sae0 in sorted({s.split("__")[0] for s in d1.sae.unique()}):
    for task in d1.task.unique():
        den_g = d1[(d1.sae == sae0) & (d1.task == task)]
        cb = den_g[den_g.condition == "clean_B"].drop_duplicates("pair_id").set_index("pair_id").D
        ids, cbv = cb.index, cb.values
        et = eff(den_g, "full_along_U", ids, cbv)
        r = dict(sae=sae0, task=task); a, l0, _ = arch_of(sae0); r.update(arch=a, l0_nom=l0)
        for ad in ("", "lin", "isot"):
            s = sae0 + (f"__{ad}" if ad else "")
            g = d1[(d1.sae == s) & (d1.task == task)]
            ef = eff(g, "feat_A_along_U", ids, cbv)
            r[f"cap_{ad or 'base'}"] = np.nanmean(ef) / np.nanmean(et) if ef is not None else np.nan
        rows.append(r)
L = pd.DataFrame(rows); L.to_csv(f"{OUT}/arch_ladder_cells.csv", index=False)
LL = L.groupby(["arch", "l0_nom"], as_index=False)[["cap_base", "cap_lin", "cap_isot"]].mean()
LL["gain_lin"] = LL.cap_lin - LL.cap_base; LL["gain_isot"] = LL.cap_isot - LL.cap_base; LL["isot_share_of_lin"] = LL.gain_isot / LL.gain_lin
print("\nladder (task mean)"); print(LL.round(3).to_string(index=False)); LL.to_csv(f"{OUT}/arch_ladder.csv", index=False)
