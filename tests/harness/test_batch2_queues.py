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
    assert "bundle" in ids and "publish" in ids and all(f"{c.split('/')[-1][:-5]}_fin" in ids for c in q.configs() if not c.endswith(("P32.yaml", "P44.yaml", "P68.yaml", "P69.yaml")))   # the placebo sets have no stage 3; P68/P69 are stage-1-only (CPU threshold_stats reads their caches)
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
    for cmd in re.findall(r'"([^"]*configs/batch[23456]/P\d+\.yaml[^"]*)"', body):
        cfg = re.search(r"configs/batch[23456]/P\d+\.yaml", cmd).group(0)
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


STATUS_SAMPLE = """# Queue pilot-x5-server

updated 2026-12-03 12:20:14 IST; slots ['0', '1', '2', '3']

| unit | status | attempts | slots | note |
|---|---|---|---|---|
| P40_s2[0] | done | 1 | 0 | 4.0 min |
| P40_s3[0] | done | 2 | 1 | 434.4 min |
| P40_s3[1] | failed | 2 | 3 | exit -9 |
| P40_s3[3] | failed | 2 | 0 | exit -9 |
| GP_P40 | failed | 2 |  | exit 1 |
| P40_fin | skipped | 0 |  | a dependency failed |
| publish | running | 1 |  |  |
"""


def test_rerun_plan_maps_failed_units_to_only_ids(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import rerun_plan as RP
    q = yaml.safe_load((ROOT / "queue" / "pilot-x5-server.yaml").read_text()) if (ROOT / "queue" / "pilot-x5-server.yaml").exists() else \
        {"tag": "t", "jobs": [{"id": i} for i in ("P40_s3", "P40_fin", "GP_P40", "bundle", "publish")]}
    rows = RP.parse_status(STATUS_SAMPLE)
    assert len(rows) == 7 and rows[2]["unit"] == "P40_s3[1]"
    (tmp_path / "GP_P40.log").write_text("Traceback ...\nRuntimeError: profile asks for cuda but CUDA is not available\n")
    report, only = RP.plan({"jobs": [{"id": i} for i in ("P40_s3", "P40_fin", "GP_P40", "bundle", "publish")]}, rows, tmp_path)
    assert only == ["P40_fin", "GP_P40"]                       # workers collapse into the finalize job, the probe is its own id; publish is not rerun
    txt = {u: c for u, _, c in report}
    assert "HOST RAM" in txt["P40_s3[1]"] and "profile asks for cuda" in txt["GP_P40"] and "dependency" in txt["P40_fin"]


def _boxp(env_extra, qfile):
    import os
    env = {**os.environ, "QUEUES": str(qfile), "BOXP_GUARD_ONLY": "1", "BOXP_SKIP_GOLDEN": "1", **env_extra}
    return subprocess.run(["bash", "scripts/slurm_boxp.sbatch"], cwd=ROOT, env=env, capture_output=True, text=True)


def test_boxp_node_guard(tmp_path):
    """Fresh-node safety: a resubmit on another node clears the cache-producing markers, and refuses when stage-3 units were finished on the old node."""
    import shutil
    tag = "pytest-nodeguard"
    q = tmp_path / "pilot-xtest-server.yaml"
    q.write_text(yaml.safe_dump({"tag": tag, "profile": "server", "jobs": [{"id": "prefetch", "kind": "script", "script": "scripts/run_prefetch.py", "args": []}]}))
    m = ROOT / "runs" / "_queue" / tag
    shutil.rmtree(m, ignore_errors=True)
    try:
        m.mkdir(parents=True)
        (m / ".node").write_text("some-other-node\n")
        for n in ("prefetch.done", "preflight.done", "P1_s1.done", "P1_s2[0].done", "S_g2.done", "GP_P1.done"):
            (m / n).write_text("{}")
        r = _boxp({}, q)
        assert r.returncode == 0, r.stdout + r.stderr
        left = sorted(p.name for p in m.glob("*.done"))
        assert left == ["GP_P1.done"], left                        # downloads / preflight / stage 1-2 / fits cleared, the probe marker kept
        assert (m / ".node").read_text().strip() != "some-other-node"
        (m / ".node").write_text("some-other-node\n")
        (m / "P1_s3[0].done").write_text("{}")
        r = _boxp({}, q)
        assert r.returncode == 1 and "mix two sets of rotations" in r.stdout
        assert _boxp({"ALLOW_MIXED_ROTATIONS": "1"}, q).returncode == 0
    finally:
        shutil.rmtree(m, ignore_errors=True)


def test_boxp_queues_exist_on_the_boxp_branch_and_sort_ladder_first():
    names = [p.name for p in QUEUES if "x6b" in p.name or "x8b" in p.name]
    if not names:
        pytest.skip("the Box P queues live on the branch batch5-boxp")
    assert sorted(names) == ["pilot-x6b-server.yaml", "pilot-x8b-server.yaml"]
    text = (ROOT / "scripts" / "slurm_boxp.sbatch").read_text()
    assert text.index("pilot-x8b-server.yaml") < text.index("pilot-x6b-server.yaml")           # the wrapper runs the ladder first


def test_batch6_configs_are_generated_valid_and_dry_run(capsys):
    from harness import run as R
    from harness.config import ExpConfig
    rc = subprocess.run([sys.executable, "scripts/make_batch6_configs.py", "--check"], cwd=ROOT, capture_output=True, text=True)
    assert rc.returncode == 0, rc.stdout + rc.stderr
    files = sorted((ROOT / "configs" / "batch6").glob("P*.yaml"))
    assert {f.stem for f in files} == {"P60", "P61", "P62", "P63"}
    for p in files:
        c = ExpConfig.load(p)
        if p.stem in ("P60", "P61"):
            assert {"feat_A_along_U_s125", "feat_A_along_U_s300"} <= set(c.directions.conditions) and "diffmean" in c.directions.estimators
        else:
            assert {"slin", "lin", "rlin", "plin", "linr4", "linr256"} <= {cell.sae.addon for cell in c.cells if cell.sae.addon}
        rc = R.main(["--config", str(p), "--profile", "server", "--dry-run"])
        assert rc in (0, 2) and json.loads(capsys.readouterr().out)["jobs"], p


def test_batch7_configs_and_queue(capsys):
    from harness import run as R
    from harness.config import ExpConfig
    rc = subprocess.run([sys.executable, "scripts/make_batch7_configs.py", "--check"], cwd=ROOT, capture_output=True, text=True)
    assert rc.returncode == 0, rc.stdout + rc.stderr
    for p in sorted((ROOT / "configs" / "batch7").glob("P6[4-7].yaml")):
        c = ExpConfig.load(p)
        assert (p.stem in ("P66", "P67")) or {"lin", "slin", "iso", "isot", "mslin", "nrslin", "fslin", "hslin", "h2slin"} <= {cell.sae.addon for cell in c.cells if cell.sae.addon}
        assert {"full_along_U_s25", "full_along_U_s1000", "feat_A_tit_s25", "feat_A_tit_s1000"} <= set(c.directions.conditions)
        rc = R.main(["--config", str(p), "--profile", "server", "--dry-run"])
        assert rc in (0, 2) and json.loads(capsys.readouterr().out)["jobs"], p
    import yaml
    q = yaml.safe_load((ROOT / "queue" / "pilot-x10-server.yaml").read_text())
    ids = {j["id"] for j in q["jobs"]}
    assert all(d in ids for j in q["jobs"] for d in j.get("depends_on", []))
    assert "pilot-x10-server)" in (ROOT / "scripts" / "slurm_batch2.sbatch").read_text()
    q11 = yaml.safe_load((ROOT / "queue" / "pilot-x11-server.yaml").read_text())
    ids11 = [j["id"] for j in q11["jobs"]]
    assert all(d in ids11[:i] for i, j in enumerate(q11["jobs"]) for d in j.get("depends_on", []))
    assert "pilot-x11-server)" in (ROOT / "scripts" / "slurm_batch2.sbatch").read_text()
    for p in ("P68", "P69"):
        c = ExpConfig.load(ROOT / "configs" / "batch7" / f"{p}.yaml")
        assert {"isot"} == {cell.sae.addon for cell in c.cells if cell.sae.addon}
        assert R.main(["--config", str(ROOT / "configs" / "batch7" / f"{p}.yaml"), "--profile", "server", "--dry-run"]) in (0, 2) and json.loads(capsys.readouterr().out)["jobs"]


def test_batch8_architecture_configs_and_queue(capsys):
    """P70 / P71 (architecture box): seven SAEBench architectures x two L0 + Gemma Scope, 3 tasks, titration + ladder; queue resolves; dry runs plan jobs."""
    from harness import run as R
    from harness.config import ExpConfig
    rc = subprocess.run([sys.executable, "scripts/make_batch8_configs.py", "--check"], cwd=ROOT, capture_output=True, text=True)
    assert rc.returncode == 0, rc.stdout + rc.stderr
    c70 = ExpConfig.load(ROOT / "configs" / "batch8" / "P70.yaml")
    c71 = ExpConfig.load(ROOT / "configs" / "batch8" / "P71.yaml")
    dicts = {cell.sae.dict for cell in c70.cells if cell.sae.dict}
    assert len(dicts) == 14 and {d.split("_16k")[0] for d in dicts} == {"sb_standard", "sb_topk", "sb_batchtopk", "sb_jumprelu", "sb_gated", "sb_matryoshka", "sb_p_anneal"}
    assert len(c70.cells) == 45 and len(c71.cells) == 135 and {cell.sae.addon for cell in c71.cells if cell.sae.addon} == {"lin", "isot"}
    assert {"feat_A_tit_s25", "feat_A_tit_s200", "full_along_U_s25", "full_along_U_s200"} <= set(c70.directions.conditions) and c70.directions.random_seeds == 0
    import yaml
    q = yaml.safe_load((ROOT / "queue" / "pilot-x12-server.yaml").read_text())
    ids = [j["id"] for j in q["jobs"]]
    assert all(d in ids[:i] for i, j in enumerate(q["jobs"]) for d in j.get("depends_on", []))
    assert "pilot-x12-server)" in (ROOT / "scripts" / "slurm_batch2.sbatch").read_text()
    for p in ("P70", "P71"):
        assert R.main(["--config", str(ROOT / "configs" / "batch8" / f"{p}.yaml"), "--profile", "server", "--dry-run"]) in (0, 2) and json.loads(capsys.readouterr().out)["jobs"]


def test_batch9_generality_and_calibration_configs_and_queue(capsys):
    """P72-P75 (generality + calibration box): L0 dose-response at four depths, architectures at 4k/65k, lin/isot calibration across step sizes; one queue."""
    from harness import run as R
    from harness.config import ExpConfig
    rc = subprocess.run([sys.executable, "scripts/make_batch9_configs.py", "--check"], cwd=ROOT, capture_output=True, text=True)
    assert rc.returncode == 0, rc.stdout + rc.stderr
    cs = {p: ExpConfig.load(ROOT / "configs" / "batch9" / f"{p}.yaml") for p in ("P72", "P73", "P74", "P75", "P76", "P77")}
    assert len(cs["P73"].cells) == 60 and len(cs["P72"].cells) == 84 and len(cs["P74"].cells) == 54 and len(cs["P75"].cells) == 36
    assert {cell.sae.addon for cell in cs["P74"].cells} == {None, "lin", "isot"}
    assert len(cs["P76"].cells) == 18 and len(cs["P77"].cells) == 12 and {cell.sae.addon for cell in cs["P76"].cells} == {None}
    assert {"feat_A_along_U_s125", "feat_A_along_U_s150", "feat_A_along_U_s200", "feat_A_along_U_s300"} <= set(cs["P76"].directions.conditions) and "feat_A_along_U_s200" not in cs["P74"].directions.conditions
    assert len({cell.sae.dict for cell in cs["P72"].cells}) == 28
    for c in cs.values():
        assert {"feat_A_tit_s25", "feat_A_tit_s200", "full_along_U_s25", "full_along_U_s200"} <= set(c.directions.conditions) and c.directions.random_seeds == 0
    import yaml
    q = yaml.safe_load((ROOT / "queue" / "pilot-x13-server.yaml").read_text())
    ids = [j["id"] for j in q["jobs"]]
    assert all(d in ids[:i] for i, j in enumerate(q["jobs"]) for d in j.get("depends_on", []))
    assert all(j in ids for j in ("PGP_P72", "PGP_P73", "PGP_P74", "PGP_P75", "GP_P76", "GP_P77", "P76_fin", "P77_fin"))
    assert "pilot-x13-server)" in (ROOT / "scripts" / "slurm_batch2.sbatch").read_text()
    assert "TOY" in ids and (ROOT / "scripts" / "toy_sparse_shrinkage.py").exists() and "toy_sparse_shrinkage.py" in (ROOT / "scripts" / "slurm_batch2.sbatch").read_text()
    assert "scripts/toy_sparse_shrinkage.py" in (ROOT / "scripts" / "bundle_results.py").read_text()
    for p in cs:
        assert R.main(["--config", str(ROOT / "configs" / "batch9" / f"{p}.yaml"), "--profile", "server", "--dry-run"]) in (0, 2) and json.loads(capsys.readouterr().out)["jobs"]


def test_toy_sparse_shrinkage_smoke(tmp_path):
    """The ground-truth toy runs end to end (tiny config) and writes the columns the analysis reads."""
    rc = subprocess.run([sys.executable, "scripts/toy_sparse_shrinkage.py", "--smoke", "--out", str(tmp_path), "--workers", "1"], cwd=ROOT, capture_output=True, text=True)
    assert rc.returncode == 0, rc.stdout + rc.stderr
    import pandas as pd
    d = pd.read_csv(tmp_path / "toy_results.csv")
    assert {"sae", "pca", "dense_ae"} == set(d.family) and {"standard", "topk", "batchtopk", "jumprelu", "gated", "matryoshka"} <= set(d.arch)
    assert {"cap_0.0625", "cap_1.0", "cap_16.0", "cap_lin_1.0", "cap_isot_1.0", "stein_gain", "alpha_isot", "fvu", "l0"} <= set(d.columns)
    pca = d[d.arch == "pca"].iloc[0]
    assert abs(pca["cap_0.0625"] - pca["cap_16.0"]) < 1e-3          # a linear readout cannot depend on the step size


class _FakeTok:
    """Word-level tokenizer: ' word' and 'word' are one token each, punctuation and newline separate tokens (enough for the pair builders' length / single-token-answer checks)."""

    def __init__(self):
        self.vocab = {}

    def encode(self, text):
        import re
        return [self.vocab.setdefault(t, len(self.vocab) + 10) for t in re.findall(r" ?\w+|\S|\n", text)]


def test_natural_sets_schema_and_invariants(tmp_path):
    """harness.natural builds both tasks in the pilot row schema; invariants hold; train and test prompts are disjoint; the filter-relevant fields exist; the set round-trips through save/load."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_natural_sets as BN
    from harness import natural as N
    from harness import tasks as T
    tok = _FakeTok()
    for task in N.NATURAL_TASKS:
        p = BN.build(tok, task, "fake", "rev", tmp_path)
        rows, meta = T.load_set(p)
        assert meta["settings"]["filter_mode"] == "strict" and len(rows) >= (300 if task == "number_agreement" else 150)
        assert not T.check_invariants(rows), T.check_invariants(rows)[:2]
        tr = {r["clean_prompt"] for r in rows if r["split"] == "train"} | {r["corrupt_prompt"] for r in rows if r["split"] == "train"}
        te = {r["clean_prompt"] for r in rows if r["split"] == "test"} | {r["corrupt_prompt"] for r in rows if r["split"] == "test"}
        assert tr and te and not (tr & te)               # a prompt of a test pair never occurs in a training pair
        r = rows[0]
        assert r["ans_A"] != r["ans_B"] and r["ans_A"] in r["cand_ids"] and r["T"] == len(r["clean_ids"]) and r["first_diff"] < r["T"]
        assert r["clean_prompt"].count("\n") == 6          # six few-shot lines, then the query
    p = N.generate_pairs("number_agreement", 40, 1)
    assert all((q.clean_target_str, q.corrupt_target_str) in ((" is", " are"), (" are", " is")) for q in p)


def test_batch10_configs_and_queues(capsys):
    """P78-P87: generated files are current; cell counts; the new condition families are present; two queues are well-formed; profiles allow the ids; smoke recipes exist."""
    import yaml
    from harness import run as R
    from harness.config import ExpConfig
    rc = subprocess.run([sys.executable, "scripts/make_batch10_configs.py", "--check"], cwd=ROOT, capture_output=True, text=True)
    assert rc.returncode == 0, rc.stdout + rc.stderr
    ids = [f"P{i}" for i in range(78, 90)]
    cs = {p: ExpConfig.load(ROOT / "configs" / "batch10" / f"{p}.yaml") for p in ids}
    n = {p: len(c.cells) for p, c in cs.items()}
    assert n == {"P78": 18, "P79": 12, "P80": 27, "P81": 18, "P82": 24, "P83": 24, "P84": 24, "P85": 18, "P86": 18, "P87": 18, "P88": 27, "P89": 18}, n
    assert {"feat_B_zero", "feat_A_zero"} <= set(cs["P78"].conditions) and "feat_A_along_U_splice" in cs["P78"].directions.conditions
    assert {"steer_x0.25", "feat_steer_x4"} <= set(cs["P80"].directions.conditions)
    assert {"opt_steer_x1", "feat_opt_steer_x4", "steer_x1"} <= set(cs["P88"].directions.conditions)
    assert {c.task for c in cs["P82"].cells} == {"country_capital", "number_agreement"}
    assert cs["P86"].model == "gemma-3-4b-pt" and cs["P87"].model_revision.startswith("cc012e0a")
    for p in ids:
        assert p in (ROOT / "profiles" / "server.yaml").read_text()
    sb = (ROOT / "scripts" / "slurm_batch2.sbatch").read_text()
    for tag in ("pilot-x14-server", "pilot-x14b-server", "pilot-x15-server"):
        q = yaml.safe_load((ROOT / "queue" / f"{tag}.yaml").read_text())
        jid = [j["id"] for j in q["jobs"]]
        assert all(d in jid[:i] for i, j in enumerate(q["jobs"]) for d in j.get("depends_on", [])) and f"{tag})" in sb
        assert {"bundle", "publish"} <= set(jid)
    q = yaml.safe_load((ROOT / "queue" / "pilot-x14-server.yaml").read_text())
    jid = {j["id"]: j for j in q["jobs"]}
    assert {"T_skip_L12", "T_skip_L18", "T_topk40", "T_topk80", "SE_P78", "SE_P79", "PF_P84", "PF_P85"} <= set(jid)
    assert {"T_topk40", "T_topk80"} <= set(jid["P84_s1"]["depends_on"]) and {"T_skip_L12", "T_skip_L18"} <= set(jid["P85_s1"]["depends_on"])
    assert "scripts/stein_along_u.py" in (ROOT / "scripts" / "bundle_results.py").read_text()
    for p in ids:
        if p in ("P82", "P83"):               # their prompt sets are built on the server (gated tokenizers): scripts/build_natural_sets.py
            continue
        assert R.main(["--config", str(ROOT / "configs" / "batch10" / f"{p}.yaml"), "--profile", "server", "--dry-run"]) in (0, 2) and json.loads(capsys.readouterr().out)["jobs"]


def test_natural_configs_load_in_the_runner_without_family_lists(tmp_path):
    """P82 / P83 prompt sets (family 'natural') need no fit_families / eval_families: the Runner constructor accepts them."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_natural_sets as BN
    import types
    from harness import natural as N
    from harness import run as R
    from harness.config import ExpConfig
    from harness.profile import load_profile
    import dataclasses
    for task in N.NATURAL_TASKS:
        BN.build(_FakeTok(), task, "fake", "rev", tmp_path / "prompt_sets")
    cfg = ExpConfig.load(ROOT / "configs" / "batch10" / "P82.yaml")
    cfg = dataclasses.replace(cfg, prompt_sets={t: f"natural_{t}.jsonl.gz" for t in N.NATURAL_TASKS}, generic=None)
    prof = dataclasses.replace(load_profile("dev"), data_root=str(tmp_path / "prompt_sets"))
    R.Runner(cfg, prof, types.SimpleNamespace(tiny=True, smoke=False, dry_run=True, config="x", allow_dirty=True, finalize_only=False, cpu_only=True, worker=None))


def test_setup_server_survives_a_flaky_package_server():
    """setup_server.sh must not re-download when the venv already matches the lock, must retry the download, and must continue with a matching venv if the network stays down."""
    rc = subprocess.run(["bash", "-n", "scripts/setup_server.sh"], cwd=ROOT, capture_output=True, text=True)
    assert rc.returncode == 0, rc.stderr
    s = (ROOT / "scripts" / "setup_server.sh").read_text()
    assert "skipping the package download" in s and "UV_HTTP_TIMEOUT" in s and "for try in 1 2 3 4" in s and "continuing with it" in s
    assert s.index("env_ok()") < s.index("uv pip sync")
    assert '--index-url "$TORCH_INDEX" --extra-index-url https://pypi.org/simple' in s          # NVIDIA wheels from PyPI's CDN, not pypi.nvidia.com via the PyTorch index
