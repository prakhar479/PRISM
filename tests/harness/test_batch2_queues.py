"""Batch-2 configs and queues: generated files in sync, every config dry-runs, every queue's jobs / scripts / download targets resolve."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
QUEUES = sorted((ROOT / "queue").glob("pilot-x*-server.yaml"))


def test_batch2_configs_are_generated_valid_and_dry_run(capsys):
    from harness import run as R
    from harness.config import ExpConfig
    rc = subprocess.run([sys.executable, "scripts/make_batch2_configs.py", "--check"], cwd=ROOT, capture_output=True, text=True)
    assert rc.returncode == 0, rc.stdout + rc.stderr
    files = sorted((ROOT / "configs" / "batch2").glob("P*.yaml"))
    assert {f.stem for f in files} == {"P20", "P21", "P22", "P23", "P24", "P25", "P26", "P27", "P28"}
    for p in files:
        c = ExpConfig.load(p)
        assert all(cell.role == "exploratory" for cell in c.cells)
        rc = R.main(["--config", str(p), "--profile", "server", "--dry-run"])
        plan = json.loads(capsys.readouterr().out)
        assert rc in (0, 2) and plan["jobs"], p


def test_batch2_protocol_in_every_config():
    """Catalogue S10: DAS v2 with the kl objective (or the difference of means), >= 2 independent seeds, random nulls."""
    from harness.config import ExpConfig, parse_das2
    for p in sorted((ROOT / "configs" / "batch2").glob("P*.yaml")):
        d = ExpConfig.load(p).directions
        ests = [e for e in d.estimators if e != "diffmean"]
        assert d.random_seeds >= 5 and all(parse_das2(e)["objective"] == "kl" for e in ests), p
        seeds = {parse_das2(e)["seed"] for e in ests}
        assert len(seeds) >= 2 or p.stem == "P22", (p, seeds)


@pytest.mark.skipif(not QUEUES, reason="the queue files live on the branches batch2-atlas / batch2-repair")
@pytest.mark.parametrize("qpath", QUEUES, ids=lambda p: p.stem)
def test_batch2_queue_resolves(qpath):
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_prefetch as rp
    from harness.queue import Queue
    q = Queue.load(qpath)
    for c in q.configs():
        assert (ROOT / c).exists(), c
    for j in q.jobs:
        if j.kind == "script":
            assert (ROOT / j.script).exists(), j.script
        for dep in j.depends_on or []:
            assert dep in {x.id for x in q.jobs}, (j.id, dep)
    t = rp.targets(q)
    repos = {m[0] for m in t["models"]}
    assert repos & {"google/gemma-2-2b", "google/gemma-3-1b-pt"}
    assert len(t["saes"]) >= 2
    ids = {j.id for j in q.jobs}
    assert "bundle" in ids and "publish" in ids and all(f"{c.split('/')[-1][:-5]}_fin" in ids for c in q.configs() if not c.endswith(("P32.yaml", "P44.yaml")))   # the placebo sets have no stage 3
    # every experiment of the queue is allowed by every profile
    for prof in ("dev", "run", "server"):
        allowed = yaml.safe_load((ROOT / "profiles" / f"{prof}.yaml").read_text())["allowed_experiments"]
        assert all(Path(c).stem in allowed for c in q.configs()), prof


def test_batch3_configs_are_generated_valid_and_dry_run(capsys):
    from harness import run as R
    from harness.config import ExpConfig, parse_das2
    rc = subprocess.run([sys.executable, "scripts/make_batch3_configs.py", "--check"], cwd=ROOT, capture_output=True, text=True)
    assert rc.returncode == 0, rc.stdout + rc.stderr
    files = sorted((ROOT / "configs" / "batch3").glob("P*.yaml"))
    assert {f.stem for f in files} == {"P30", "P31", "P32", "P33", "P34", "P35", "P36"}
    for p in files:
        c = ExpConfig.load(p)
        assert all(cell.role == "exploratory" for cell in c.cells)
        if c.directions is not None:                      # P32 (placebo) fits nothing
            ests = [e for e in c.directions.estimators if e != "diffmean"]
            assert all(parse_das2(e)["objective"] == "kl" for e in ests), p
        rc = R.main(["--config", str(p), "--profile", "server", "--dry-run"])
        plan = json.loads(capsys.readouterr().out)
        assert rc in (0, 2) and plan["jobs"], p


def test_batch3_queue_selectors_and_smoke_recipes_match_cells():
    """Every `--only-sae` selector of the smoke recipes matches at least one cell of its config (a recipe that selects nothing would die in the smoke job)."""
    import re
    from harness.config import ExpConfig
    from harness.run import select_cells
    text = (ROOT / "scripts" / "slurm_batch2.sbatch").read_text()
    body = text[text.index("pilot-x3-server)"):text.index('*) echo "ERROR: no smoke recipe')]
    n = 0
    for cmd in re.findall(r'"([^"]*configs/batch[2345]/P\d+\.yaml[^"]*)"', body):
        cfg = re.search(r"configs/batch[2345]/P\d+\.yaml", cmd).group(0)
        sels = re.findall(r"--only-sae (\S+)", cmd)
        if sels:
            n += 1
            assert select_cells(ExpConfig.load(ROOT / cfg).cells, sels), cmd
    assert n >= 18


def test_batch3_queues_one_per_branch():
    for name in ("pilot-x3-server", "pilot-x4-server"):
        assert (ROOT / "queue" / f"{name}.yaml").exists()


def test_batch4_configs_are_generated_valid_and_dry_run(capsys):
    from harness import run as R
    from harness.config import ExpConfig, parse_das2
    rc = subprocess.run([sys.executable, "scripts/make_batch4_configs.py", "--check"], cwd=ROOT, capture_output=True, text=True)
    assert rc.returncode == 0, rc.stdout + rc.stderr
    files = sorted((ROOT / "configs" / "batch4").glob("P*.yaml"))
    assert {f.stem for f in files} == {"P40", "P42", "P43", "P44"}
    for p in files:
        c = ExpConfig.load(p)
        assert all(cell.role == "exploratory" for cell in c.cells)
        if c.directions is not None:
            assert all(parse_das2(e)["objective"] == "kl" for e in c.directions.estimators if e != "diffmean"), p
        rc = R.main(["--config", str(p), "--profile", "server", "--dry-run"])
        assert rc in (0, 2) and json.loads(capsys.readouterr().out)["jobs"], p


def test_batch4_p40_dictionaries_match_the_training_jobs():
    """Every trained dictionary P40 names is produced by a T_* job of queue pilot-x5 (same name), with the intended flags."""
    from harness.config import ExpConfig
    q = yaml.safe_load((ROOT / "queue" / "pilot-x5-server.yaml").read_text())
    made = {}
    for j in q["jobs"]:
        if j.get("script") == "scripts/train_dictionary.py":
            a = j["args"]
            made[a[a.index("--name") + 1]] = a
    want = {c.sae.dict.split(":", 1)[1] for c in ExpConfig.load(ROOT / "configs" / "batch4" / "P40.yaml").cells if str(c.sae.dict or "").startswith("trained:")}
    assert want == set(made) and len(want) == 24, want ^ set(made)
    assert "--diff-coef" in made["klftd3_L18_16k"] and made["klftd3_L18_16k"][made["klftd3_L18_16k"].index("--diff-coef") + 1] == "3"
    assert "--diff-coef" not in made["mseft_L12_16k"] and made["mseft_L12_16k"][1] == "mseft"


def test_batch5_configs_are_generated_valid_and_dry_run(capsys):
    from harness import run as R
    from harness.config import ExpConfig, parse_das2
    rc = subprocess.run([sys.executable, "scripts/make_batch5_configs.py", "--check"], cwd=ROOT, capture_output=True, text=True)
    assert rc.returncode == 0, rc.stdout + rc.stderr
    files = sorted((ROOT / "configs" / "batch5").glob("P*.yaml"))
    assert {f.stem for f in files} == {"P50", "P51", "P52", "P53", "P54"}
    for p in files:
        c = ExpConfig.load(p)
        assert all(cell.role == "exploratory" for cell in c.cells)
        assert all(parse_das2(e)["objective"] == "kl" for e in c.directions.estimators if e != "diffmean")
        addons = {cell.sae.addon for cell in c.cells if cell.sae.addon}
        assert {"lin", "linxh", "thr50"} <= addons, p
        rc = R.main(["--config", str(p), "--profile", "server", "--dry-run"])
        assert rc in (0, 2) and json.loads(capsys.readouterr().out)["jobs"], p
