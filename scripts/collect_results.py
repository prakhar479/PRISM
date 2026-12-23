#!/usr/bin/env python
"""Collect every published run of every results branch into one place: results_all/.

    python scripts/collect_results.py            # after `git fetch`; local `runs/` directories are included

results_all/raw/<exp>/<run_hash>/   extracted files (git-ignored; directions/*.npz left on the branches)
results_all/runs.csv                one row per run: what it is, where it came from, whether it is the canonical copy
results_all/cells.csv               one row per (run, task, layer, dictionary, add-on, estimator family): capture per step size, effects, flips
results_all/tables.csv              where the script-job tables (fidelity, gain probes, toy, ...) are

One estimator for every cell table (the paper's): capture = mean over DAS seeds of (mean feature effect / mean true effect), effects on the answer logit difference
against the clean corrupt prompt, pairs passing f_pilot. rise2 = capture(2) - capture(1/4)."""
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results_all"
RAW = OUT / "raw"
KEEP = (".json", ".csv", ".parquet", ".txt", ".md", ".log")
PS = (25, 50, 100, 200, 400)
# the run each committed analysis was computed from, where a newer copy of the same cells exists: the earliest complete run (checked by matching cap values against
# analysis/batch7, batch8 and batch9 CSVs: max |diff| 0-0.004, newer copies 0.02-0.05), except P78/P79, whose analysis used the second of three runs
PAPER_RUNS = {("P65", "06e5d125cba5"), ("P66", "ffeba82c5050"), ("P67", "e4ca1da3e932"), ("P70", "65b7f8d332e8"), ("P71", "363da8f4affb"), ("P72", "b2a470232c9e"),
              ("P73", "c5aab8881bef"), ("P74", "77875b37dc64"), ("P75", "ec47ca3fcf55"), ("P76", "d5617a602e1e"), ("P77", "27c780e98049"), ("P78", "8b622ba2c16d"),
              ("P79", "0484a404d26c"), ("P80", "8bbb93cc7ea1"), ("P81", "7f31e5cea2ee"), ("P86", "ea46aa1db61e")}

def git(*a, binary=False):
    r = subprocess.run(["git", "-C", str(ROOT), *a], check=True, capture_output=True)
    return r.stdout if binary else r.stdout.decode()


def blob_sha(p: Path) -> str:
    data = p.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def split(path: str):
    """results_server/<tag>/runs/<exp>/<hash>/<rest>  or  runs/<exp>/<hash>/<rest> -> (tag, exp, hash, rest)"""
    p = path.split("/")
    if len(p) >= 6 and p[0] == "results_server" and p[2] == "runs" and p[3] != "_queue":
        return p[1], p[3], p[4], "/".join(p[5:])
    return None


def scan():
    """(exp, hash) -> {source: {rest: (blob, tag)}}; sources are results branches (with commit time)."""
    runs, when = defaultdict(dict), {}
    for line in git("for-each-ref", "--format=%(refname:short) %(committerdate:unix)", "refs/remotes/origin/results").splitlines():
        ref, t = line.rsplit(" ", 1)
        when[ref] = int(t)
        for ln in git("ls-tree", "-r", ref, "--", "results_server").splitlines():
            meta, path = ln.split("\t", 1)
            s = split(path)
            if s:
                tag, exp, h, rest = s
                runs[(exp, h)].setdefault(ref, {})[rest] = (meta.split()[2], tag)
    return runs, when


def extract(runs, when):
    """One copy per run: the source with a complete manifest, then the most files, then the newest."""
    proc = subprocess.Popen(["git", "-C", str(ROOT), "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def blob(sha):
        proc.stdin.write((sha + "\n").encode()); proc.stdin.flush()
        n = int(proc.stdout.readline().split()[2])
        data = proc.stdout.read(n); proc.stdout.read(1)
        return data

    chosen = {}
    for (exp, h), src in sorted(runs.items()):
        def score(ref):
            f = src[ref]
            st = json.loads(blob(f["manifest.json"][0])).get("status") if "manifest.json" in f else None
            return (st == "complete", len(f), when[ref])
        best = max(src, key=score)
        d = RAW / exp / h
        for rest, (sha, _) in src[best].items():
            if rest.endswith(KEEP):
                p = d / rest
                if not p.exists() or blob_sha(p) != sha:           # a newer copy of the same run replaces the old file
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(blob(sha))
        chosen[(exp, h)] = dict(branch=best, server_tag=next(iter(src[best].values()))[1], n_sources=len(src))
    proc.stdin.close(); proc.wait()
    return chosen


def local_runs(chosen):
    for man in sorted((ROOT / "runs").glob("*/*/manifest.json")):
        exp, h = man.parent.parent.name, man.parent.name
        if exp.startswith("_") or (exp, h) in chosen:
            continue
        d = RAW / exp / h
        for f in man.parent.rglob("*"):
            if f.is_file() and f.name.endswith(KEEP):
                p = d / f.relative_to(man.parent)
                if not p.exists():
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(f.read_bytes())
        chosen[(exp, h)] = dict(branch="local runs/", server_tag="local", n_sources=1)


COLS = ["pair_id", "task", "layer", "sae", "condition", "estimator", "logit_A", "logit_B", "top1_id", "ans_A_id", "f_pilot"]


def cond(feat: bool, p: int) -> str:
    if p == 100:
        return "feat_A_along_U" if feat else "full_along_U"
    return f"feat_A_tit_s{p}" if feat else f"full_along_U_s{p}"


def cells(path: Path) -> list:
    import pyarrow.parquet as pq
    have = set(pq.ParquetFile(path).schema.names)
    d = pd.read_parquet(path, columns=[c for c in COLS if c in have])
    if "f_pilot" in d:
        d = d[d.f_pilot.astype(bool)]
    if not len(d):
        return []
    d = d.assign(D=d.logit_A - d.logit_B, flipA=(d.top1_id == d.ans_A_id).astype(float), estimator=d.estimator.fillna("").astype(str))
    d["family"] = d.estimator.str.replace(r"_s\d+$", "", regex=True)
    rows = []
    for (task, layer, sae), g in d.groupby(["task", "layer", "sae"], sort=True):
        cb = g[g.condition == "clean_B"].drop_duplicates("pair_id").set_index("pair_id").D
        if not len(cb):
            continue
        ids = cb.index
        fa = g[g.condition == "full_A"].groupby("pair_id").D.mean().reindex(ids)
        ca = g[g.condition == "clean_A"].groupby("pair_id").D.mean().reindex(ids)
        feat = g[g.condition == "feat_A_along_U"]
        for fam in sorted(feat.family.unique()):
            gf = g[g.family == fam]
            base, add = (str(sae).split("__") + ["none"])[:2]
            r = dict(task=task, layer=int(layer), dictionary=base, addon=add, family=fam, n_pairs=len(ids), n_seeds=gf.estimator.nunique(),
                     D_clean_A=ca.mean(), D_clean_B=cb.mean(), effect_full=(fa - cb).mean())
            for p in PS:
                E, F = [], []
                for is_feat in (True, False):
                    x = gf[gf.condition == cond(is_feat, p)]
                    if x.empty:
                        break
                    E.append(x.groupby(["estimator", "pair_id"]).D.mean().unstack(0).reindex(ids).sub(cb, axis=0))
                    F.append(x.groupby(["estimator", "pair_id"]).flipA.mean().unstack(0).reindex(ids))
                if len(E) == 2:
                    r[f"cap_{p}"] = float(np.mean(E[0].mean() / E[1].mean()))
                    r[f"effect_U_{p}"] = float(E[1].mean().mean())
                    r[f"flip_true_{p}"], r[f"flip_feat_{p}"] = float(F[1].mean().mean()), float(F[0].mean().mean())
            if "cap_100" not in r:
                continue
            r["share_U"] = r["effect_U_100"] / r["effect_full"] if r["effect_full"] == r["effect_full"] and r["effect_full"] else np.nan
            if "cap_25" in r and "cap_200" in r:
                r["rise2"] = r["cap_200"] - r["cap_25"]
            rows.append(r)
    return rows


def main() -> int:
    runs, when = scan()
    chosen = extract(runs, when)
    local_runs(chosen)
    index, allcells, tables = [], [], []
    for (exp, h), c in sorted(chosen.items()):
        d = RAW / exp / h
        man = json.loads((d / "manifest.json").read_text()) if (d / "manifest.json").exists() else {}
        cfg = man.get("config") or {}
        git_ = man.get("git") or {}
        row = dict(exp=exp, run=h, name=cfg.get("name"), description=(cfg.get("description") or "").strip(), status=man.get("status", "no manifest"),
                   smoke=bool(man.get("smoke")), tiny=bool(man.get("tiny")), created=man.get("created", ""), commit=str(git_.get("commit", ""))[:10],
                   tags=",".join(git_.get("tags") or []), **c, table=man.get("table", ""))
        if man.get("table"):
            tables.append(dict(exp=exp, run=h, name=cfg.get("name"), file=str((d / man["table"]).relative_to(ROOT)), exists=(d / man["table"]).exists()))
        pp = d / "per_pair.parquet"
        row["cellset"] = ""
        if pp.exists() and not row["smoke"] and not row["tiny"]:
            got = cells(pp)
            for r in got:
                allcells.append(dict(exp=exp, run=h, **r))
            if got:
                row.update(tasks=" ".join(sorted({r["task"] for r in got})), layers=" ".join(map(str, sorted({r["layer"] for r in got}))), n_cells=len(got))
                row["cellset"] = str(hash(tuple(sorted((r["task"], r["layer"], r["dictionary"], r["addon"], r["family"]) for r in got))))
        index.append(row)
        print(f"{exp} {h} {row['status']} cells={row.get('n_cells', 0)}", flush=True)
    I = pd.DataFrame(index)
    # canonical: the newest complete, non-smoke copy of the same experiment over the same cells (older ones are replicates)
    I["role"] = np.where(I.smoke | I.tiny, "smoke", np.where(I.status != "complete", "incomplete", "canonical"))
    I["pinned"] = [(e, r) in PAPER_RUNS for e, r in zip(I.exp, I.run)]
    ok = I[(I.role == "canonical") & (I.cellset != "")].sort_values(["pinned", "created"])
    I.loc[ok.index[ok.duplicated(["exp", "cellset"], keep="last")], "role"] = "replicate"
    I.drop(columns="cellset").to_csv(OUT / "runs.csv", index=False)
    words = lambda x: " ".join(sorted(set(" ".join(x.dropna().astype(str)).split())))
    rows = []
    for exp, g in I[I.role != "smoke"].groupby("exp"):
        rows.append(dict(exp=exp, name=g.name.dropna().iloc[0] if g.name.notna().any() else "", description=next((d for d in g.description if d), ""), runs=len(g),
                         canonical=" ".join(g[g.role == "canonical"].run), tasks=words(g.tasks) if "tasks" in g else "", branches=words(g.branch)))
    order = lambda s: s.str.extract(r"(\d+)")[0].fillna(0).astype(int)
    pd.DataFrame(rows).sort_values("exp", key=order, kind="stable").to_csv(OUT / "experiments.csv", index=False)
    C = pd.DataFrame(allcells).merge(I[["exp", "run", "role", "server_tag"]], on=["exp", "run"])
    C.to_csv(OUT / "cells.csv", index=False, float_format="%.5g")
    # small script tables of canonical runs are copied next to the index (raw/ is git-ignored); larger ones stay in raw/ and on their branch
    role = {(r.exp, r.run): r.role for r in I.itertuples()}
    for t in tables:
        src = ROOT / t["file"]
        t["role"] = role[(t["exp"], t["run"])]
        t["copy"] = ""
        if t["exists"] and t["role"] == "canonical" and src.stat().st_size < 300_000:
            dst = OUT / "tables" / f"{t['exp']}_{t['run']}_{src.name}"
            dst.parent.mkdir(exist_ok=True); dst.write_bytes(src.read_bytes()); t["copy"] = str(dst.relative_to(ROOT))
    # per-pair derived tables of the analyses (steering, splice, gain): copied so that one folder holds them
    for f in ("batch10/x14/splice_cells.csv", "batch10/x14/steer_cells.csv", "batch10/x15/steer_opt_cells.csv", "batch10/x16/gain_vs_capture.csv", "batch10/x16/natural_cells.csv", "batch10/x16/seed_cells.csv", "batch10/x17/skip_cells.csv", "batch10/x17/l12_recipes.csv"):
        src = ROOT / "analysis" / f
        (OUT / "tables").mkdir(exist_ok=True); (OUT / "tables" / f.replace("/", "_")).write_bytes(src.read_bytes())
    pd.DataFrame(tables).to_csv(OUT / "tables.csv", index=False)
    print(f"runs {len(I)} ({I.role.value_counts().to_dict()}), cell rows {len(C)}, tables {len(tables)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
