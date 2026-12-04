#!/usr/bin/env python
"""Turn a finished (or cut) queue's status into the exact rerun command.

    python scripts/rerun_plan.py --queue queue/pilot-x7-server.yaml                      # reads runs/_queue/<tag>/queue_status.md and the unit logs
    python scripts/rerun_plan.py --queue queue/pilot-x7-server.yaml --status <file> --logs <dir> --old-commit <40-hex>

Lists every failed / skipped / unfinished unit with the cause read from its log (exit -9 = the kernel killed it: host RAM; CUDA out of memory; traceback line),
maps them to the queue ids `ONLY=` understands (stage-3 workers `P40_s3[1]` -> the experiment's `_fin` job, which pulls its workers back in; finished workers
are skipped), and prints the command. A re-tag normally re-runs stage 3 from scratch (the run hash includes the commit): `HL_RESUME_COMMIT=<full commit of the
interrupted run>` continues the same run directory with the newer code (harness.run). Run it on the box that ran the queue, before checking out the fix."""
import argparse
import re
import sys
from pathlib import Path

import yaml

import _bootstrap  # noqa: F401
from harness.profile import REPO_ROOT

ROW = re.compile(r"^\|\s*(?P<unit>[^|]+?)\s*\|\s*(?P<status>[^|]+?)\s*\|\s*(?P<attempts>[^|]*?)\s*\|\s*(?P<slots>[^|]*?)\s*\|\s*(?P<note>[^|]*?)\s*\|\s*$")
BAD = ("failed", "skipped", "running", "pending", "queued")


def parse_status(text: str):
    rows = []
    for ln in text.splitlines():
        m = ROW.match(ln)
        if m and m["unit"] not in ("unit", "---") and not m["unit"].startswith("-"):
            rows.append(m.groupdict())
    return rows


def base_id(unit: str) -> str:
    return re.sub(r"\[[^\]]*\]$", "", unit)            # P40_s3[1] -> P40_s3


def cause(unit: str, note: str, logs: Path | None) -> str:
    if "exit -9" in note or "exit -137" in note:
        c = "killed by the kernel (SIGKILL): HOST RAM, not GPU memory"
    elif "dependency failed" in note:
        return "skipped: a dependency failed"
    else:
        c = note or "?"
    if logs is not None:
        stem = re.sub(r"\[(\d+)\]", r"_\1", unit)
        for cand in (logs / f"{stem}.log", logs / f"{base_id(unit)}.log"):
            if cand.exists():
                tail = cand.read_text(errors="replace")[-6000:]
                if re.search(r"CUDA out of memory|OutOfMemoryError", tail):
                    c += "; CUDA out of memory in the log"
                tb = [ln for ln in tail.splitlines() if re.match(r"^\w*(Error|Exception)\b|^RuntimeError|^FileNotFoundError|^SystemExit", ln)]
                if tb:
                    c += f"; last error: {tb[-1][:140]}"
                break
    return c


def plan(queue: dict, rows, logs: Path | None = None):
    ids = {j["id"] for j in queue["jobs"]}
    bad = [r for r in rows if r["status"] in BAD]
    only, report = [], []
    for r in bad:
        b = base_id(r["unit"])
        if b in ("bundle", "publish"):                    # the slurm script adds both to every ONLY run
            continue
        report.append((r["unit"], r["status"], cause(r["unit"], r["note"], logs)))
        m = re.match(r"^(?P<exp>[A-Za-z0-9]+)_s(?P<st>[123])$", b)
        if m and f"{m['exp']}_fin" in ids:                # a stage unit of an experiment: its finalize job pulls the stages in
            only.append(f"{m['exp']}_fin")
        elif b in ids:
            only.append(b)
    seen = []
    for o in only:
        if o not in seen:
            seen.append(o)
    return report, seen


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queue", required=True)
    ap.add_argument("--status", default=None)
    ap.add_argument("--logs", default=None)
    ap.add_argument("--old-commit", default=None, help="full 40-hex commit of the interrupted run (default: HEAD of this checkout)")
    a = ap.parse_args(argv)
    q = yaml.safe_load(Path(a.queue).read_text())
    tag = q["tag"]
    status = Path(a.status) if a.status else REPO_ROOT / "runs" / "_queue" / tag / "queue_status.md"
    logs = Path(a.logs) if a.logs else status.parent
    if not status.exists():
        print(f"no status file at {status}")
        return 2
    rows = parse_status(status.read_text())
    report, only = plan(q, rows, logs if logs.exists() else None)
    print(f"queue {tag}: {len(rows)} units, {len(report)} not done")
    for u, s, c in report:
        print(f"  {u:22s} {s:8s} {c}")
    if not only:
        print("nothing to rerun" if not report else "no rerunnable id found (check the queue file)")
        return 0
    old = a.old_commit
    if not old:
        import subprocess
        old = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    print("\nRerun (stage-3 units already finished are skipped; the fix must be in the checkout you run from):")
    print("  # 1. record the interrupted run's commit BEFORE checking out the fixed code:   OLD=$(git rev-parse HEAD)")
    print(f"  # 2. git fetch origin --tags && git checkout <fixed tag> && git status --short")
    print(f"  HL_RESUME_COMMIT={old} ONLY={','.join(only)} sbatch scripts/slurm_batch2.sbatch")
    print("  # (omit HL_RESUME_COMMIT only if the failed units are not stage-3 workers, e.g. a probe or a fidelity job)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
