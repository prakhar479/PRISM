#!/usr/bin/env python
"""DEV: tables and verdicts of batch 4's training branch (branch batch4-train; docs/NEXT_BATCH4_PLAN.md, catalogue O5).

    python scripts/make_train.py --runs results_server/pilot-x5-server/runs --out analysis/batch4_train
    python scripts/make_train.py --runs tests/_tiny_runs --out /tmp/train --boot 20          # plumbing check

Reads P40 (per_pair.parquet), the gain probe (runs/PG) and the PF fidelity run. Dictionaries of a (task, layer) cell: `gs` (Gemma Scope), klft (KL+MSE),
mseft (MSE-only control), klftd1 / klftd3 (KL+MSE + difference loss), mseftd1 (MSE + difference loss); each plain and with the scalar gain.
Rules (written before the run; ties below ~0.07-0.1 in capture, S10; a cell counts when its base gap >= 0.05):
  T1  KL matters beyond extra training:   capture(klft) - capture(mseft) >= bar in >= 3 of the cells. bar = max(0.10, 2 x the median |capture difference| between independent
                                          training seeds (klft vs klftr, klftd3 vs klftd3r)).
  T2  the difference loss helps:          max over klftd1 / klftd3 / klftd10 of capture - capture(klft) >= bar AND gap lower by >= 0.05 AND held-out CE delta not worse
                                          than klft by more than +0.02, in >= 3 of the cells.
  T3  training subsumes the gain:         |capture(best difference dictionary + gain) - capture(best difference dictionary)| <= 0.05 in >= 3 of the cells.
  T4  the gain still matters for the published recipe: capture(klft + gain) - capture(klft) >= bar in >= 3 of the cells."""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
import make_pilot as mp
import make_repair as mr

NEED, CELLS = 3, 5
MIN_EFFECT = 0.10
DICTS = ("gs", "klft", "mseft", "klftd1", "klftd3", "mseftd1")


TRAINED_RE = re.compile(r"(?:^|_|:)(mseftd1|klftd10|klftd3r|klftd3|klftd1|klftr|klft|mseft)_L\d+_16k")


def family(base: str) -> str:
    """'L18_klftd1_L18_16k' / 'trained:klftd1_L18_16k' -> klftd1; a Gemma Scope name (L18_16k_l074) -> gs."""
    m = TRAINED_RE.search(base)
    return m.group(1) if m else "gs"


def wide(t: pd.DataFrame, col: str) -> pd.DataFrame:
    """(task, layer) x (family, plain|gain) for one column."""
    d = t.assign(fam=[family(b) for b in t.base], var=np.where(t.addon == "", "plain", t.addon))
    return d.pivot_table(index=["task", "layer"], columns=["fam", "var"], values=col, aggfunc="mean")


def verdicts(t: pd.DataFrame):
    """t: one row per cell with task, layer, base, addon, capture, gap and (optional) ce_delta. -> list of (rule, text, holds, n_counted)."""
    cap, gap = wide(t, "capture"), wide(t, "gap")
    ce = wide(t, "ce_delta") if "ce_delta" in t and t.ce_delta.notna().any() else None
    out = {"T1": [], "T2": [], "T3": [], "T4": []}
    # the noise floor of TRAINING itself: |capture| differences between independent training seeds (klft vs klftr, klftd3 vs klftd3r); effects must exceed 2x its median
    pairs = [abs(cap.loc[k].get(("klft", "plain"), np.nan) - cap.loc[k].get(("klftr", "plain"), np.nan)) for k in cap.index] + \
            [abs(cap.loc[k].get(("klftd3", "plain"), np.nan) - cap.loc[k].get(("klftd3r", "plain"), np.nan)) for k in cap.index]
    pairs = [x for x in pairs if np.isfinite(x)]
    floor = float(np.median(pairs)) if len(pairs) >= 3 else 0.0
    thr = max(MIN_EFFECT, 2 * floor)
    for key in cap.index:
        g0 = gap.loc[key].get(("gs", "plain"), np.nan)
        if not np.isfinite(g0) or g0 < mr.GAP_MIN:
            continue
        c = lambda f, v="plain": cap.loc[key].get((f, v), np.nan)
        g = lambda f, v="plain": gap.loc[key].get((f, v), np.nan)
        out["T1"].append(c("klft") - c("mseft") >= thr)
        best = max(("klftd1", "klftd3", "klftd10"), key=lambda f: c(f) if np.isfinite(c(f)) else -9)
        dce = np.nan if ce is None else ce.loc[key].get((best, "plain"), np.nan) - ce.loc[key].get(("klft", "plain"), np.nan)
        out["T2"].append(bool(c(best) - c("klft") >= thr and g("klft") - g(best) >= 0.05 and np.isfinite(dce) and dce <= 0.02))   # fail closed without CE
        out["T3"].append(bool(abs(c(best, "gain") - c(best)) <= 0.05))
        out["T4"].append(bool(c("klft", "gain") - c("klft") >= thr))
    names = {"T1": "KL matters beyond extra training (klft - mseft >= 0.10)", "T2": "the difference loss helps (capture +0.10, gap -0.05, CE <= +0.02, vs klft)",
             "T3": "training subsumes the gain (|gain effect on the best difference dictionary| <= 0.05)", "T4": "the gain still helps the published recipe (klft + gain >= +0.10)"}
    res = []
    for k, v in out.items():
        n, h = len(v), int(sum(v))
        verdict = "UNCLEAR (fewer than 3 cells with a stable gap)" if n < NEED else ("YES" if h >= NEED else "NO")
        res.append((k, f"{names[k]}: {verdict} ({h} of {n} cells; effect bar {thr:.2f}, training-seed floor {floor:.3f})", h >= NEED and n >= NEED, n))
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default="analysis/batch4_train")
    ap.add_argument("--boot", type=int, default=200)
    a = ap.parse_args()
    runs = mp.load_runs(Path(a.runs))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = ["# Batch-4 training branch (exploratory, post hoc; scripts/make_train.py)", ""]
    if "P40" not in runs:
        rep.append("no complete P40 run")
    else:
        t = mr.cell_rows(runs["P40"], a.boot, "P40")
        pf = pd.concat([pd.read_csv(r["dir"] / "fidelity.csv") for r in runs.get("PF", []) if (r["dir"] / "fidelity.csv").exists()
                        and r["manifest"]["config"].get("identity", {}).get("config") == "P40"] or [pd.DataFrame()])
        t = mr.join_fidelity(t, pf if len(pf) else None)
        t.to_csv(out / "T_cells.csv", index=False)
        for col, what in (("capture", "capture of the rank-8 DAS subspace"), ("gap", "feature-only gap NLDR(full) - NLDR(feat_A_errB)"), ("ce_delta", "held-out CE delta (nats)")):
            if col in t and t[col].notna().any():
                rep += [f"## {what}", "```", wide(t, col).round(3).to_string(), "```", ""]
        rep += ["## Verdicts", *[f"- **{k}** {txt}" for k, txt, _, _ in verdicts(t)], ""]
        for r in runs.get("PD", []):
            pass
        info = []
        for r in runs.get("PD", []):
            f = r["dir"] / "info.json"
            if f.exists():
                import json
                d = json.loads(f.read_text())
                info.append({"name": d["name"], "mode": d["mode"], "diff_coef": d.get("diff_coef", 0), "ce_before": d["eval_before"].get("ce_delta"),
                             "ce_after": d["eval_after"].get("ce_delta"), "steps": d["steps"]})
        if info:
            rep += ["## Fine-tunes (held-out CE delta before / after)", "```", pd.DataFrame(info).round(3).to_string(index=False), "```", ""]
    (out / "TRAIN.md").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
