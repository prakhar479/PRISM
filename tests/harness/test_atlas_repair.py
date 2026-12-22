"""scripts/make_atlas.py and scripts/make_repair.py on tiny runs (plumbing and bookkeeping; the numbers of a random model mean nothing)."""
import subprocess
import types
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))


def _atlas_cfg(tmp_path, layers=(1, 2, 3, 4, 5)):
    d = yaml.safe_load((ROOT / "configs" / "batch2" / "P20.yaml").read_text())
    cells = []
    for L in layers:
        for task in ("people_cities", "ioi_control"):
            for l0 in ("small", "big"):
                c = [x for x in d["cells"] if x["task"] == task][0]
                cells.append({**c, "layer": L, "sae": {"dict": f"gs2_1b_all_L{L}_16k_{l0}"}})
    d["cells"] = cells
    d["prompt_sets"] = {k: v for k, v in d["prompt_sets"].items() if k in ("people_cities", "ioi_control")}
    d.update(bootstrap=20, smoke_pairs=5)
    d["directions"].update(estimators=["das8v2_kl_s0", "das8v2_kl_s1"], random_seeds=2)
    p = tmp_path / "P20_tiny.yaml"
    p.write_text(yaml.safe_dump(d))
    return p


@pytest.mark.slow
def test_make_atlas_on_tiny_runs(tmp_path, monkeypatch):
    from harness import run as R
    import make_atlas as ma
    monkeypatch.setattr(ma, "mask_low_effect", lambda t: t.assign(no_effect=False))       # tiny random models have no real effect: do not mask (the masking has its own tests)
    cfg = _atlas_cfg(tmp_path)
    assert R.main(["--config", str(cfg), "--profile", "dev", "--tiny", "--smoke", "--allow-dirty"]) == 0
    rc = subprocess.run([sys.executable, "scripts/run_dict_fidelity.py", "--config", str(cfg), "--tiny", "--n-windows", "4", "--n-boot", "20",
                         "--extras", "--diff-pairs", "4", "--allow-dirty"], cwd=ROOT, capture_output=True, text=True)
    assert rc.returncode == 0, rc.stderr[-800:]
    rc = subprocess.run([sys.executable, "scripts/gain_probe.py", "--config", str(cfg), "--tiny", "--smoke", "--n-random", "4", "--allow-dirty"],
                        cwd=ROOT, capture_output=True, text=True)
    assert rc.returncode == 0, rc.stderr[-800:]
    pgrun = sorted((ROOT / "tests" / "_tiny_runs" / "PG").glob("*/manifest.json"), key=lambda q: q.stat().st_mtime)[-1].parent
    pgt = pd.read_csv(pgrun / "gain_probe.csv")
    assert np.isfinite(pgt[pgt.group == "all"].gamma_U).all() and (pgt[pgt.group == "all"].n_U == 2).all()          # along the two cached DAS rotations
    out = tmp_path / "atlas"
    sys.argv = ["make_atlas.py", "--runs", str(ROOT / "tests" / "_tiny_runs"), "--out", str(out), "--boot", "20"]
    assert ma.main() == 0
    cells = pd.read_csv(out / "atlas_cells.csv")
    p20 = cells[cells.exp == "P20"]
    assert len(p20) == 5 * 2 * 2 and set(p20.n_seeds) == {2} and (p20.capture_sd >= 0).all()
    assert (out / "atlas_curves_P20.csv").exists() and (out / "atlas_h3_P20.csv").exists()
    text = (out / "ATLAS.md").read_text()
    assert "H3 (P20)" in text and "## H4" in text
    met = pd.read_csv(out / "atlas_metrics.csv")
    assert {"fvu", "ce_delta"} <= set(met.metric)


def test_h3_and_h4_logic_on_planted_curves():
    import make_atlas as ma
    layers = list(range(26))
    dip = pd.DataFrame({"task": "t", "layer": layers, "capture": [0.9 - 0.3 * np.exp(-((L - 12) / 3.0) ** 2) for L in layers],
                        "capture_sd_seed": 0.03})
    h = ma.h3_rows(dip).iloc[0]
    assert h.min_layer == 12 and h.in_mid_third and h.holds and h.dip > 0.15
    mono = dip.assign(capture=[0.9 - 0.01 * L for L in layers])
    assert not ma.h3_rows(mono).iloc[0].in_mid_third
    flat = dip.assign(capture=[0.8 + 0.001 * (L % 3) for L in layers], capture_sd_seed=0.05)
    assert not ma.h3_rows(flat).iloc[0].holds
    mt = pd.DataFrame([{"set": "x", "task": "ALL", "metric": "fvu", "spearman_pooled": -0.3, "spearman_within_layer": -0.2},
                       {"set": "x", "task": "ALL", "metric": "splice_over_noise", "spearman_pooled": -0.8, "spearman_within_layer": -0.75}])
    assert ma.h4_verdict(mt)[0].startswith("GO (splice_over_noise")
    mt2 = mt.assign(spearman_pooled=[-0.8, -0.5], spearman_within_layer=[-0.8, -0.4])
    assert ma.h4_verdict(mt2)[0].startswith("NO-GO")
    assert ma.h4_verdict(pd.DataFrame())[0].startswith("NOT RUN")


def test_within_layer_rank_correlation_removes_the_depth_trend():
    import make_atlas as ma
    rows = []
    rng = np.random.default_rng(0)
    for L in range(6):
        for j in range(5):
            m = rng.normal()
            rows.append({"task": "t", "layer": L, "capture": 0.1 * L + 0.05 * m, "metric": 10 * L + m})   # metric tracks depth AND the within-layer noise
    d = pd.DataFrame(rows)
    assert ma.rank_demeaned(d, "capture", "metric", ["task", "layer"]) > 0.9
    shuffled = d.assign(metric=d.metric.sample(frac=1, random_state=1).to_numpy())
    assert abs(ma.rank_demeaned(shuffled.assign(metric=shuffled.groupby("layer").metric.transform(lambda s: s.sample(frac=1, random_state=2).to_numpy())),
                                "capture", "metric", ["task", "layer"])) < 0.6


def _cells(rows):
    base = {"exp": "P23", "n_pairs": 150, "capture": 0.7, "capture_sd_seed": 0.02, "oracle": False, "k": 0, "kind": "base", "base": "B", "addon": ""}
    out = []
    for r in rows:
        out.append({**base, **r})
    return pd.DataFrame(out)


def _rule_frame(sens, var, rnd, k=8, gap=0.3, hi=0.05, dce=-0.01):
    rows = [{"task": "T", "layer": 1, "sae": "B", "gap": gap}]
    for kind, c, h in (("sens", sens, sens + 0.05), ("var", var, var + 0.05), ("rnd", rnd, hi)):
        rows.append({"task": "T", "layer": 1, "sae": f"B__{kind}{k}", "addon": f"{kind}{k}", "kind": kind, "k": k, "oracle": False, "gap": gap * (1 - c),
                     "closure_ref": c, "closure_ref_lo": c - 0.05, "closure_ref_hi": h, "d_ce_delta": dce})
    return _cells(rows)


def test_h1_rule_on_planted_closures():
    import make_repair as mr
    good = pd.concat([_rule_frame(0.6, 0.1, 0.02, k=k).assign(task=t) for t in ("A", "B") for k in (2, 8, 32)])
    rows, verdict = mr.h1_rule(good, (2, 8, 32), 2)
    assert verdict.startswith("GO") and rows.holds.all() and (rows.passes == 3).all()
    tie = pd.concat([_rule_frame(0.3, 0.28, 0.02, k=k).assign(task=t) for t in ("A", "B") for k in (2, 8, 32)])
    assert mr.h1_rule(tie, (2, 8, 32), 2)[1].startswith("NO-GO")                    # sens not 2x var
    noise = pd.concat([_rule_frame(0.6, 0.1, 0.0, k=k, hi=0.7).assign(task=t) for t in ("A", "B") for k in (2, 8, 32)])
    assert mr.h1_rule(noise, (2, 8, 32), 2)[1].startswith("NO-GO")                  # inside the random-subspace CI
    costly = pd.concat([_rule_frame(0.6, 0.1, 0.02, k=k, dce=0.05).assign(task=t) for t in ("A", "B") for k in (2, 8, 32)])
    assert mr.h1_rule(costly, (2, 8, 32), 2)[1].startswith("NO-GO")                 # raises the CE splice cost
    small = pd.concat([_rule_frame(0.6, 0.1, 0.02, k=k, gap=0.02).assign(task=t) for t in ("A", "B") for k in (2, 8, 32)])
    assert mr.h1_rule(small, (2, 8, 32), 2)[1].startswith("UNCLEAR")                # gap below GAP_MIN: nothing counted


def test_h2_and_h6_verdicts_on_planted_closures():
    import make_repair as mr

    def p27(clin, mlp, cmlp, kl_gap, sens, klsens):
        rows = [{"exp": "P27", "task": "T", "layer": 1, "sae": "B", "gap": 0.4, "addon": "", "closure_ref": np.nan},
                {"exp": "P27", "task": "T", "layer": 1, "sae": "L1_klft", "gap": kl_gap, "addon": "", "closure_ref": np.nan}]
        for a, c in (("clin", clin), ("mlp1024", mlp), ("cmlp1024", cmlp), ("lin", 0.1), ("sens32", sens)):
            rows.append({"exp": "P27", "task": "T", "layer": 1, "sae": f"B__{a}", "gap": 0.4 * (1 - c), "addon": a, "closure_ref": c})
        rows.append({"exp": "P27", "task": "T", "layer": 1, "sae": "L1_klft__sens32", "gap": 0.4 * (1 - klsens), "addon": "sens32", "closure_ref": klsens})
        return _cells(rows)
    assert "decoder problem" in mr.h2_verdict(p27(0.5, 0.6, 0.55, 0.3, 0.5, 0.7))[0][2]
    assert "information problem" in mr.h2_verdict(p27(0.05, 0.6, 0.1, 0.3, 0.5, 0.7))[0][2]
    assert "mixed" in mr.h2_verdict(p27(0.02, 0.05, 0.03, 0.3, 0.5, 0.7))[0][2]
    st = mr.h6_verdict(p27(0.5, 0.6, 0.55, 0.28, 0.5, 0.7))[0]               # klft closes 0.30, sens32 0.5, together 0.7
    assert st[-1] is True and abs(st[1] - 0.3) < 1e-9
    assert mr.h6_verdict(p27(0.5, 0.6, 0.55, 0.28, 0.5, 0.52))[0][-1] is False


@pytest.mark.slow
def test_make_repair_on_tiny_runs(tmp_path):
    import yaml
    import make_repair as mr
    import fit_sensitivity as fs
    from harness import run as R
    for smoke in (["--smoke"], []):
        assert fs.main(["--tiny", *smoke, "--layers", "1", "--generic", "generic/pile10k_6000x128_skip100.json"]) == 0
    d = yaml.safe_load((ROOT / "configs" / "batch2" / "P23.yaml").read_text())
    base = [c for c in d["cells"] if c["task"] == "people_cities" and not c["sae"].get("addon")][0]
    modes = ["lin", "var4", "sens4", "rnd4", "osens4", "ovar4", "fis4"]
    d["cells"] = [{**base, "layer": 1, "sae": {"width": "16k", "l0": 40, "rule": "explicit"}}] + \
                 [{**base, "layer": 1, "sae": {"width": "16k", "l0": 40, "rule": "explicit", "addon": m}} for m in modes]
    d["prompt_sets"] = {"people_cities": d["prompt_sets"]["people_cities"]}
    d.update(bootstrap=20, smoke_pairs=5)
    d["directions"].update(estimators=["das8v2_kl_s0", "das8v2_kl_s1"], random_seeds=2)
    cfg = tmp_path / "P23_tiny.yaml"
    cfg.write_text(yaml.safe_dump(d))
    assert R.main(["--config", str(cfg), "--profile", "dev", "--tiny", "--smoke", "--allow-dirty"]) == 0
    rc = subprocess.run([sys.executable, "scripts/run_dict_fidelity.py", "--config", str(cfg), "--tiny", "--n-windows", "4", "--n-boot", "20",
                         "--allow-dirty"], cwd=ROOT, capture_output=True, text=True)
    assert rc.returncode == 0, rc.stderr[-800:]
    out = tmp_path / "repair"
    sys.argv = ["make_repair.py", "--runs", str(ROOT / "tests" / "_tiny_runs"), "--out", str(out), "--boot", "20"]
    assert mr.main() == 0
    t = pd.read_csv(out / "repair_cells_P23.csv")
    assert len(t) == 8 and set(t.kind) == {"base", "lin", "var", "sens", "rnd", "fis"} and t[t.addon == "osens4"].oracle.all()
    assert {"closure_ref", "closure_own", "dcapture", "ce_delta", "d_ce_delta"} <= set(t.columns)
    assert (out / "REPAIR.md").exists() and "H1 rule on P23" in (out / "REPAIR.md").read_text()


def test_capture_is_masked_where_the_subspace_has_no_effect():
    """P22: the difference-of-means direction does nothing below layer 6, so 'capture' there is a ratio of noise (-1.5 .. 7.9)."""
    import make_atlas as ma
    t = pd.DataFrame({"capture_feat_A_along_U": [3.2, 0.9, 0.8, 5.0], "full_nldr": [0.001, 0.6, 0.10, 0.5],
                      "random_p95_full_nldr": [0.0, 0.01, 0.0, 0.48]})
    m = ma.mask_low_effect(t)
    assert list(m.no_effect) == [True, False, True, True]                  # tiny effect / not above the null + 0.05
    assert np.isnan(m.capture_feat_A_along_U[[0, 2, 3]]).all() and m.capture_feat_A_along_U[1] == 0.9


def test_grid_effects_separate_width_and_sparsity():
    import make_atlas as ma
    rows = []
    for L in (7, 13):
        for w, dw in (("16k", -0.05), ("65k", 0.0), ("262k", 0.05)):
            for l0, dl in (("small", -0.1), ("medium", 0.0), ("big", 0.1)):
                rows.append({"task": "t", "layer": L, "sae": f"L{L}_gs2_1b_L{L}_{w}_{l0}", "capture": 0.6 + dw + dl})
    g = ma.grid_effects(pd.DataFrame(rows)).set_index(["factor", "level"]).capture_dev
    assert abs(g[("l0v", "big")] - 0.1) < 1e-9 and abs(g[("l0v", "small")] + 0.1) < 1e-9 and abs(g[("width", "262k")] - 0.05) < 1e-9


def test_gain_probe_statistics_on_planted_gains():
    import torch
    import gain_probe as gp
    g = torch.Generator().manual_seed(0)
    dx = torch.randn(400, 32, generator=g)
    mask = torch.ones(400, dtype=torch.bool)
    s = gp.gamma_stats(dx, 0.7 * dx, mask, 12, 8, seed=1)
    assert abs(s["gamma_whole"] - 0.7) < 1e-6 and abs(s["gamma_rand_mean"] - 0.7) < 1e-6 and s["gamma_rand_sd"] < 1e-6
    assert abs(s["cos_err_dx"] - 1.0) < 1e-6 and abs(s["rel_dx_err"] - 0.3) < 1e-6              # the error is attenuated signal
    noise = torch.randn(400, 32, generator=g)
    t = gp.gamma_stats(dx, 0.9 * dx + 0.5 * noise, mask, 12, 8, seed=1)
    assert abs(t["gamma_whole"] - 0.9) < 0.05 and t["cos_err_dx"] < 0.5                          # error that is mostly NOT signal
    half = torch.zeros(400, dtype=torch.bool)
    half[:200] = True
    assert gp.gamma_stats(dx, torch.cat([0.5 * dx[:200], 1.0 * dx[200:]]), half, 4, 8, seed=1)["gamma_whole"] == pytest.approx(0.5, abs=1e-6)
    assert np.isnan(gp.gamma_stats(dx, dx, torch.zeros(400, dtype=torch.bool), 4, 8, seed=1)["gamma_whole"])


@pytest.mark.slow
def test_gain_probe_on_the_placebo_set_tiny(tmp_path):
    import yaml
    from harness import run as R
    d = yaml.safe_load((ROOT / "configs" / "batch2" / "P23.yaml").read_text())
    base = [c for c in d["cells"] if c["task"] == "people_cities" and not c["sae"].get("addon")][0]
    d["cells"] = [{**base, "layer": L, "sae": {"width": "16k", "l0": {1: 40, 2: 53}[L], "rule": "explicit"}, "fit_families": ["pc_en_placebo"],
                   "eval_families": ["pc_en_placebo"]} for L in (1, 2)]
    d["prompt_sets"] = {"people_cities": "prompt_sets/people_cities_placebo.jsonl.gz"}
    d.pop("generic", None)
    d.update(bootstrap=20, smoke_pairs=5, conditions=["feat_A_errB"])
    d["directions"].update(estimators=["das8v2_kl_s0"], random_seeds=2)
    cfg = tmp_path / "PG_tiny.yaml"
    cfg.write_text(yaml.safe_dump(d))
    for st in ("1", "2"):
        assert R.main(["--config", str(cfg), "--profile", "dev", "--tiny", "--smoke", "--allow-dirty", "--stage", st]) == 0
    rc = subprocess.run([sys.executable, "scripts/gain_probe.py", "--config", str(cfg), "--tiny", "--smoke", "--all-test", "--n-random", "4"],
                        cwd=ROOT, capture_output=True, text=True)
    assert rc.returncode == 0, rc.stderr[-1000:]
    run = sorted((ROOT / "tests" / "_tiny_runs" / "PG").glob("*/manifest.json"), key=lambda q: q.stat().st_mtime)[-1].parent
    t = pd.read_csv(run / "gain_probe.csv")
    assert set(t.group) == {"all", "ctx", "last"} and set(t.layer) == {1, 2} and np.isfinite(t[t.group == "all"].gamma_whole).all()
    assert abs(t[t.group == "ctx"].dx_energy_share.values[0] + t[t.group == "last"].dx_energy_share.values[0] - 1.0) < 1e-6
    assert "gamma_U" in t                                   # stages 1-2 only (placebo): no cached rotation, so the along-U columns are empty by design


def test_fidelity_protocol_controls_vanish_for_a_perfect_dictionary_and_separate_splice_from_noise():
    import torch
    from harness import fidelity as Fd
    from harness.batching import Budget
    from harness.model import tiny_gemma2
    m = tiny_gemma2(300, n_layers=4, seed=0)
    ids = [list(map(int, np.random.default_rng(i).integers(3, 300, 24))) for i in range(6)]

    class Exact:
        kind, layer, width = "custom", 1, "t"
        b_dec = torch.zeros(64)
        def to_device(self, d):
            return self
        def decompose_rows(self, X, block_latents=None, device=None):
            x = X.reshape(-1, X.shape[-1]).float()
            return x.clone(), torch.zeros_like(x), torch.zeros(len(x), dtype=torch.long)

    per = Fd.measure(m, Exact(), 1, ids, 2, Budget(max_tokens=64, max_rows=3), torch.device("cpu"), extras=True, protocol=True)
    s = Fd.summarize(per, 6 * 21, n_boot=5)
    for k in ("ce_delta", "perturb_delta", "shuffle_delta", "perturb_half_delta", "perturb_double_delta"):
        assert abs(s[k]) < 1e-5, k                       # no error: splice, noise and shuffle all equal the clean run
    from harness import dicts as Dct
    sae = Dct.random_dict(64, 128, "jumprelu", seed=1, thr=0.3, layer=1)
    per = Fd.measure(m, sae, 1, ids, 2, Budget(max_tokens=64, max_rows=3), torch.device("cpu"), extras=True, protocol=True)
    s = Fd.summarize(per, 6 * 21, n_boot=5)
    assert s["perturb_double_delta"] != s["perturb_half_delta"] and np.isfinite(s["splice_over_perturb"]) and np.isfinite(s["splice_over_shuffle"])
    assert abs(s["splice_over_perturb"] - s["ce_delta"] / s["perturb_delta"]) < 1e-6


# ----------------------------------------------------------------------------- batch 3 analysis rules
def test_make_gain_rules():
    import pandas as pd
    import make_gain as G
    rows = []
    for task in ("a", "b", "c"):
        for L in (11, 13, 15):
            rows.append(dict(task=task, layer=L, base="d_small", sae="d_small", addon="", capture=0.5))
            rows.append(dict(task=task, layer=L, base="d_small", sae="d_small__gain", addon="gain", capture=0.95 if task != "c" else 0.6))
            rows.append(dict(task=task, layer=L, base="d_small", sae="d_small__gaind", addon="gaind", capture=0.6))
    t = pd.DataFrame(rows)
    assert G.gain_go(t, "gain")["small"].startswith("GO")
    assert G.gain_go(t, "gaind")["small"].startswith("NO-GO")
    cap = pd.DataFrame({"layer": [7, 13, 15, 17, 22], "capture": [0.9, 0.5, 0.5, 0.5, 0.9]})
    assert abs(G.pca_dip(cap) - 0.4) < 1e-9
    real = pd.DataFrame(dict(task="people_cities", layer=[13, 15], dict="x", group="all", gamma_whole=[0.5, 0.5], gamma_rand_mean=[0.5, 0.5]))
    plc = pd.DataFrame(dict(layer=[13, 15], dict="x", group="all", gamma_whole=[0.52, 0.9], gamma_rand_mean=[0.5, 0.5]))
    m = G.placebo_compare(real, plc)
    assert list(m.verdict) == ["generic", "answer-specific"]


def test_make_repair_batch3_rule_fails_closed_and_sanity():
    import numpy as np
    import pandas as pd
    import make_repair as R

    def row(addon, kind, k, oracle, closure, hi, dce=np.nan, layer=13):
        return dict(task="t", layer=layer, sae="b" + ("__" + addon if addon else ""), base="b", addon=addon, kind=kind, k=k, oracle=oracle, gap=0.3,
                    closure_ref=closure, closure_ref_hi=hi, d_ce_delta=dce)
    base = row("", "base", 0, False, np.nan, np.nan)
    ok = [base, row("var32", "var", 32, False, 0.1, 0.2), row("wsens32", "wsens", 32, False, 0.5, 0.6, dce=0.0),
          row("rnd32s0", "rnd", 32, False, 0.1, 0.25, dce=0.0), row("rnd32s1", "rnd", 32, False, 0.1, 0.3, dce=0.0)]
    t = pd.DataFrame(ok + [dict(base, layer=7)] + [dict(r, layer=7) for r in ok[1:]])
    rows, verdict = R.h1_rule(t, (32,), 1, require_ce=True)
    assert verdict.startswith("GO"), verdict
    # the same win with no CE measurement must not count
    t2 = t.assign(d_ce_delta=np.nan)
    assert R.h1_rule(t2, (32,), 1, require_ce=True)[1].startswith("NO-GO")
    # a random draw whose upper CI exceeds the winner blocks it (max over draws)
    t3 = t.copy()
    t3.loc[t3.addon == "rnd32s1", "closure_ref_hi"] = 0.7
    assert R.h1_rule(t3, (32,), 1, require_ce=True)[1].startswith("NO-GO")
    s = pd.DataFrame([row("ovar1152", "var", 1152, True, 0.97, 1.0)])
    assert R.sanity_check(s) == [("t", 13, 0.97, True)]
    assert R.sanity_check(s.assign(closure_ref=0.4))[0][3] is False


def test_make_train_rules():
    import pandas as pd
    import make_train as T
    rows = []
    for task, L in (("a", 12), ("b", 12), ("c", 18), ("d", 18)):
        for fam, cap, gap, ce in (("gs", 0.5, 0.3, 0.12), ("klft", 0.6, 0.25, 0.09), ("mseft", 0.45, 0.3, 0.09), ("klftd1", 0.8, 0.1, 0.10), ("klftd3", 0.7, 0.15, 0.11)):
            base = "gs2_x" if fam == "gs" else f"trained:{fam}_L{L}_16k"
            rows.append(dict(task=task, layer=L, base=base, addon="", capture=cap, gap=gap, ce_delta=ce))
            rows.append(dict(task=task, layer=L, base=base, addon="gain", capture=min(1.0, cap + (0.02 if fam == "klftd1" else 0.2)), gap=gap, ce_delta=ce))
    v = {k: (txt, h, n) for k, txt, h, n in T.verdicts(pd.DataFrame(rows))}
    assert v["T1"][1] and v["T1"][2] == 4                 # klft beats mseft by 0.10 in all four
    assert v["T2"][1]                                     # klftd1: +0.2 capture, -0.15 gap, CE +0.01
    assert v["T3"][1] and v["T4"][1]                      # the gain adds 0.02 to klftd1 and 0.2 to klft
    # a CE cost above +0.02 fails T2, and a missing CE measurement fails it closed
    bad = pd.DataFrame(rows)
    bad.loc[bad.base.str.contains("klftd"), "ce_delta"] = 0.3
    assert not {k: h for k, _, h, _ in T.verdicts(bad)}["T2"]
    assert not {k: h for k, _, h, _ in T.verdicts(pd.DataFrame(rows).drop(columns="ce_delta"))}["T2"]


def test_switch_stats_identity_and_dead_zone():
    """gamma_both + gamma_switch equals the gamma of the whole reconstruction difference; removing the threshold raises the gain of a dictionary with a dead zone."""
    import torch
    import gain_probe as GP
    from harness import dicts as Dct
    g = torch.Generator().manual_seed(0)
    sae = Dct.random_dict(32, 128, "jumprelu", seed=3, thr=0.6)
    xa, xb = torch.randn(300, 32, generator=g), torch.randn(300, 32, generator=g)
    xb = xa + 0.15 * (xb - xa)                                   # a small difference: most of it lives below the thresholds
    mask = torch.ones(300, dtype=torch.bool)
    st = GP.switch_stats(sae, xa, xb, mask)
    from harness.sae import decompose
    xha, _, _ = decompose(sae, xa)
    xhb, _, _ = decompose(sae, xb)
    dx, dxh = (xa - xb).double(), (xha - xhb).double()
    whole = float((dx * dxh).sum() / (dx * dx).sum())
    assert abs(st["gamma_both"] + st["gamma_switch"] - whole) < 1e-4
    assert 0.0 <= st["switch_energy_share"] <= 1.0 and st["n_both"] >= 0 and st["n_switch"] >= 0
    z = GP.switch_stats(Dct.random_dict(32, 128, "jumprelu", seed=3, thr=0.0), xa, xb, mask)      # no threshold: relu IS the dictionary
    assert abs(z["gamma_nothr"] - (z["gamma_both"] + z["gamma_switch"])) < 1e-4


def test_diff_fidelity_perfect_and_shrunk_dictionaries():
    """A perfect reconstruction has gain 1 and relative difference error 0; a reconstruction shrunk by 0.8 about the origin has gain 0.8 everywhere."""
    import torch
    from harness import fidelity as Fd
    from harness.batching import Budget
    from harness.model import tiny_gemma2
    m = tiny_gemma2(300, n_layers=4, seed=0)
    ids = [list(map(int, np.random.default_rng(i).integers(3, 300, 40))) for i in range(10)]

    def make(scale):
        class D:
            kind, layer, width = "custom", 1, "t"
            b_dec = torch.zeros(64)
            def to_device(self, d):
                return self
            def decompose_rows(self, X, block_latents=None, device=None):
                x = X.reshape(-1, X.shape[-1]).float()
                return scale * x, (1 - scale) * x, torch.zeros(len(x), dtype=torch.long)
        return D()
    kw = dict(budget=Budget(max_tokens=128, max_rows=4), device=torch.device("cpu"), n_pairs=10)
    p = Fd.diff_fidelity(m, make(1.0), 1, ids, 4, **kw)
    assert abs(p["gamma_generic"] - 1) < 1e-5 and p["reldiff_generic"] < 1e-8 and abs(p["gamma_generic_rand"] - 1) < 1e-5 and p["n_diff_rows"] > 0
    s = Fd.diff_fidelity(m, make(0.8), 1, ids, 4, **kw)
    assert abs(s["gamma_generic"] - 0.8) < 1e-5 and abs(s["gamma_generic_near"] - 0.8) < 1e-5 and abs(s["reldiff_generic"] - 0.04) < 1e-6


def test_metric_vs_capture_blocks_and_l0_join():
    import pandas as pd
    import make_gain as G
    layers = list(range(12))
    pf = pd.DataFrame({"dict": [f"L{L}_gs2_1b_all_L{L}_16k_small" for L in layers], "layer": layers,
                       "gamma_generic": [0.2 + 0.05 * L for L in layers], "fvu": [(L * 7) % 5 / 5 for L in layers]})
    cap = pd.DataFrame({"layer": layers, "sae": pf["dict"], "capture": [0.1 + 0.07 * L for L in layers]})
    res, j = G.metric_vs_capture(pf, cap, n_boot=100)
    r = res.set_index("metric")
    assert abs(r.loc["gamma_generic", "rho"] - 1.0) < 1e-9 and r.loc["gamma_generic", "lo"] > 0.5 and abs(r.loc["fvu", "rho"]) < 0.9
    assert G.l0_of("x_big") == "big" and len(j) == 12


def test_gain_probe_runs_without_a_gpu_under_a_cuda_profile(monkeypatch):
    """Batch-3 server failure: the queue runs gain_probe with gpu: none (CUDA_VISIBLE_DEVICES empty) under the 'cuda' server profile; the Runner must not try to
    resolve the accelerator (RuntimeError: profile asks for cuda but CUDA is not available -> exit 1 in GP_P30 / GP_P32 / GP_P35)."""
    import types
    import torch
    from harness.profile import load_profile
    from harness.run import pick_device
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    prof = load_profile("server")
    assert prof.device == "cuda"
    with pytest.raises(RuntimeError):
        pick_device(prof, types.SimpleNamespace(tiny=False, dry_run=False, finalize_only=False))
    assert pick_device(prof, types.SimpleNamespace(tiny=False, dry_run=False, finalize_only=False, cpu_only=True)).type == "cpu"
    src = (ROOT / "scripts" / "gain_probe.py").read_text()
    assert "cpu_only=True" in src                       # the script itself asks for it


@pytest.mark.slow
def test_stage3_does_not_accumulate_bundles(tmp_path, monkeypatch):
    """Server failure of batches 4 / 5 (exit -9, host RAM): the Runner kept every cell's Bundle (train spans) for the whole run. A cell's bundle must be gone
    when the next cell starts, so a worker's memory does not grow with the number of cells."""
    from harness import run as R
    seen = []
    orig = R.Runner.bundle

    def spy(self, *a, **k):
        seen.append(len(self.bundles))                   # bundles held BEFORE this one is built
        return orig(self, *a, **k)
    monkeypatch.setattr(R.Runner, "bundle", spy)
    cfg = _atlas_cfg(tmp_path, layers=(1, 2, 3))
    assert R.main(["--config", str(cfg), "--profile", "dev", "--tiny", "--smoke", "--allow-dirty"]) == 0
    assert len(seen) >= 6 and max(seen) == 0, seen


def test_resume_commit_keeps_the_run_hash(tmp_path, monkeypatch):
    """HL_RESUME_COMMIT: newer code (a memory fix) continues the interrupted run's directory; the manifest's git block says so. Bad ids are refused."""
    from harness import run as R
    from harness.config import ExpConfig
    from harness.profile import load_profile
    import types
    cfg = ExpConfig.load(_atlas_cfg(tmp_path, layers=(1,)))
    args = types.SimpleNamespace(tiny=True, smoke=True, dry_run=True, finalize_only=False, worker=None, config="x", allow_dirty=True)
    base = R.Runner(cfg, load_profile("dev"), args)
    old = "0123456789abcdef0123456789abcdef01234567"
    monkeypatch.setenv("HL_RESUME_COMMIT", old)
    r = R.Runner(cfg, load_profile("dev"), args)
    assert r.run_hash != base.run_hash and r.git["resumed_from_commit"] == old and r.git["code_commit"] == base.git["commit"]
    monkeypatch.setenv("HL_RESUME_COMMIT", base.git["commit"])
    assert R.Runner(cfg, load_profile("dev"), args).run_hash == base.run_hash
    monkeypatch.setenv("HL_RESUME_COMMIT", "abc123")
    with pytest.raises(SystemExit):
        R.Runner(cfg, load_profile("dev"), args)


def test_ladder_verdicts_and_alignment():
    import pandas as pd
    import make_repair as R
    import make_gain as G

    def row(addon, d):
        return dict(task="t", layer=13, base="b", addon=addon, dcapture=d, closure_ref=d)
    base = lambda **kw: pd.DataFrame([row(a, kw.get(a, 0.0)) for a in R.LADDER])
    assert R.ladder(base(lin=0.4))["verdict"].iloc[0] == "X"
    no_slin = base(lin=0.4, zlin=0.4, thr50=0.2).query("addon != 'slin'")
    assert R.ladder(no_slin)["verdict"].iloc[0] == "X"                                           # slin not run: thr<p> alone never gives Z (broken decodes)
    assert R.ladder(base(lin=0.4, zlin=0.4, slin=0.35))["verdict"].iloc[0] == "Z"
    assert R.ladder(base(lin=0.4, zlin=0.4, slin=0.02))["verdict"].iloc[0] == "X"                 # the sub-threshold part alone does not carry it
    assert bool(R.ladder(base(lin=0.4, zlin=0.41))["zlin_equals_lin"].iloc[0])
    assert R.ladder(base(lin=0.4, linxh=0.3))["verdict"].iloc[0] == "C"
    assert R.ladder(base(lin=0.4, clin=0.1))["verdict"].iloc[0] == "X*"
    assert R.ladder(base(lin=0.05))["verdict"].iloc[0] == "none"
    assert R.ladder(base(lin=0.4, rlin=0.2))["verdict"].iloc[0] == "M"            # a random map of lin's size moves capture too: mechanical
    assert R.ladder(base(lin=0.4, rlin=0.01))["verdict"].iloc[0] == "X"
    assert R.ladder(base(lin=0.4, plin=0.2))["verdict"].iloc[0] == "M"             # the same map on another token's x also helps: not about THIS token
    r = R.ladder(base(lin=0.4, linr4=0.05, linr16=0.15, linr64=0.25, linr256=0.38))
    assert r["rank50"].iloc[0] == 64                                              # smallest tested rank with >= half of lin's gain
    pg = pd.DataFrame({"group": ["all"], "layer": [13], "gamma_whole": [0.6], "rel_dx_err": [np.sqrt(0.5)]})     # length ratio 0.5 - 1 + 1.2 = 0.7
    a = G.alignment(pg).iloc[0]
    assert abs(a.length_ratio - 0.7) < 1e-9 and abs(a.cos - 0.6 / np.sqrt(0.7)) < 1e-9 and abs(a.gopt - 0.6 / 0.7) < 1e-9


def test_u_stats_planted():
    import torch
    import gain_probe as GP
    g = torch.Generator().manual_seed(0)
    dx = torch.randn(400, 16, generator=g)
    U = torch.linalg.qr(torch.randn(16, 3, generator=g))[0]
    P = U @ U.T
    dxh = 0.5 * dx @ P + 2.0 * dx @ (torch.eye(16) - P)          # half length along U, double outside it
    st = GP.u_stats(dx, dxh, torch.ones(400, dtype=torch.bool), [U])
    assert abs(st["gamma_U"] - 0.5) < 1e-5 and abs(st["cos_U"] - 1.0) < 1e-5 and abs(st["length_U"] - 0.25) < 1e-5
    rot = dx @ P + 0.3 * torch.randn(400, 16, generator=g) @ P
    st2 = GP.u_stats(dx, rot, torch.ones(400, dtype=torch.bool), [U])
    assert st2["cos_U"] < 0.99 and abs(st2["gamma_U"] - 1.0) < 0.1
    assert abs(st["gamma_U_rowmed"] - 0.5) < 1e-5 and abs(st["cos_U_rowmed"] - 1.0) < 1e-5
    assert abs(st["u_energy_share"] - float((dx @ U).pow(2).sum() / dx.pow(2).sum())) < 1e-5
    # energy-weighted ratio dominated by one huge, perfectly reconstructed row; the row-wise median sees the rest (object-tracking-like)
    big = torch.zeros(400, 16)
    big[0] = 1e3 * U[:, 0]
    st3 = GP.u_stats(dx + big, 0.4 * dx + big, torch.ones(400, dtype=torch.bool), [U])
    assert st3["gamma_U"] > 0.95 and abs(st3["gamma_U_rowmed"] - 0.4) < 0.05


def test_atom_stats_sparse_vs_dense_directions():
    """A direction that IS one atom is perfectly expressible at k = 1; a random direction is not (baseline ~ k / d); a 3-atom direction is at k = 5."""
    import torch
    import gain_probe as GP
    from harness import dicts as Dct
    sae = Dct.random_dict(64, 256, "jumprelu", seed=2, thr=0.1)
    W = torch.nn.functional.normalize(sae.W_dec.float(), dim=1)
    u1 = W[7][:, None]
    s1 = GP.atom_stats(sae, [u1], n_rand=8)
    assert s1["atom_r2_k1"] > 0.999 and s1["atom_top1_cos"] > 0.999 and s1["atom_r2_rand_k5"] < 0.6
    u3 = torch.nn.functional.normalize(W[3] + W[40] + W[99], dim=0)[:, None]
    s3 = GP.atom_stats(sae, [u3], n_rand=8)
    assert s3["atom_r2_k1"] < 0.9 and s3["atom_r2_k5"] > 0.999 and s3["atom_r2_k20"] >= s3["atom_r2_k5"] - 1e-9


def test_along_u_correlations():
    import pandas as pd
    import make_gain as G
    rows, caps = [], []
    for task in ("a", "b"):
        for L in range(10):
            rows.append(dict(task=task, layer=L, dict="d", group="all", gamma_whole=0.5, gamma_U=0.1 * L, cos_U=0.1 * L + 0.2, length_U=1.0,
                             atom_r2_k5=0.05 * L + 0.1, atom_r2_rand_k5=0.05, atom_r2_k1=0.0, atom_r2_k20=0.5, atom_top1_cos=0.3))
            caps.append(dict(task=task, layer=L, capture=0.08 * L))
    tab, cor = G.along_u(pd.DataFrame(rows), pd.DataFrame(caps), n_boot=50)
    r = cor.set_index(["task", "metric"]).rho
    assert abs(r[("pooled", "gamma_U")] - 1.0) < 1e-9 and abs(r[("a", "atom_excess")] - 1.0) < 1e-9 and len(tab) == 20


def test_make_train_family_parses_run_keys():
    import make_train as T
    assert T.family("L18_klftd1_L18_16k") == "klftd1" and T.family("trained:klftd3r_L12_16k") == "klftd3r"
    assert T.family("L24_mseft_L24_16k") == "mseft" and T.family("L24_klft_L24_16k") == "klft" and T.family("L24_klftr_L24_16k") == "klftr"
    assert T.family("L18_16k_l074") == "gs" and T.family("L18_mseftd1_L18_16k") == "mseftd1" and T.family("L12_klftd10_L12_16k") == "klftd10"


def test_attenuation_verdict_rule():
    import pandas as pd
    import make_gain as G
    def t(best, plain):
        return pd.DataFrame([dict(task=k, layer=13, sae="d", s100=plain[k], best=best[k]) for k in best])
    assert G.attenuation_verdict(t({"a": .95, "b": .92, "c": .6}, {"a": .5, "b": .5, "c": .5}))[0] == "ATTENUATION"
    assert G.attenuation_verdict(t({"a": .6, "b": .7, "c": .95}, {"a": .5, "b": .5, "c": .5}))[0] == "NOT ATTENUATION"
    assert G.attenuation_verdict(t({"a": .8, "b": .8, "c": .8}, {"a": .5, "b": .5, "c": .5}))[0] == "PARTIAL"


def test_threshold_stats_core():
    """stats_for on a random JumpReLU: counts agree with a direct computation; a higher threshold hides more mass below it."""
    import torch
    import threshold_stats as TS
    from harness import dicts as Dct
    g = torch.Generator().manual_seed(0)
    X = [torch.randn(300, 32, generator=g)]
    lo = Dct.random_dict(32, 128, "jumprelu", seed=3, thr=0.2)
    hi = Dct.random_dict(32, 128, "jumprelu", seed=3, thr=1.0)
    a, b = TS.stats_for(lo, X, torch.device("cpu")), TS.stats_for(hi, X, torch.device("cpu"))
    z = X[0] @ lo.W_enc_T.T + lo.b_enc
    assert abs(a["l0"] - float((z > lo.threshold).sum() / 300)) < 1e-4
    assert b["sub_pos"] > a["sub_pos"] and b["sub_mass"] > a["sub_mass"] and b["l0"] < a["l0"]
    assert 0 < a["near_frac"] < 1 and a["n_rows"] == 300
    assert abs(a["mirror"] - float(((z < 0) & (z >= -lo.threshold)).sum() / 300)) < 1e-4 and abs(a["mirror_ratio"] - a["mirror"] / a["sub_pos"]) < 1e-6
    from harness import dicts as Dct2                                          # the scalars main() adds (same calls)
    mk = lambda: [X[0]]
    ai, at = (float(Dct2.fit_addon_safe(lo, mk, m, device=torch.device("cpu"))["info"]["alpha"]) for m in ("iso", "isot"))
    assert np.isfinite(ai) and np.isfinite(at)
    # Gaussianity fields: Gaussian inputs through a linear encoder give pre-activations that are Gaussian, so the ratios are ~1 and the excess kurtosis ~0
    assert abs(a["kurt_med"]) < 0.6 and abs(a["skew_med"]) < 0.5
    assert 0.6 < a["gauss_act_ratio"] < 1.6 and 0.6 < a["gauss_sub_ratio"] < 1.6
    # heavy-tailed inputs raise the kurtosis
    Xh = [torch.randn(300, 32, generator=g) ** 3]
    assert TS.stats_for(lo, Xh, torch.device("cpu"))["kurt_med"] > a["kurt_med"] + 1


def test_perturbation_gain_core():
    """gain_for: a lossless +/-I dictionary has gain 1 at every step; a dictionary that keeps half the directions has gain ~1/2 on isotropic steps; a threshold makes the gain depend on the step size."""
    import torch
    import perturbation_gain as PG
    from harness import dicts as Dct
    g = torch.Generator().manual_seed(0)
    X = torch.randn(500, 16, generator=g)
    eye = torch.eye(16)
    full = Dct.Dictionary(torch.cat([eye, -eye]), torch.zeros(32), torch.zeros(32), torch.cat([eye, -eye]), torch.zeros(16), "16k", 0, kind="jumprelu")
    st = PG.gain_for(full, X, rhos=(0.1, 1.0))
    assert all(abs(st[f"gamma_{k}_{r}"] - 1) < 1e-4 for k in ("iso", "diff") for r in (0.1, 1.0)), st
    half = Dct.Dictionary(torch.cat([eye[:8], -eye[:8]]), torch.zeros(16), torch.zeros(16), torch.cat([eye[:8], -eye[:8]]), torch.zeros(16), "16k", 0, kind="jumprelu")
    sh = PG.gain_for(half, X, rhos=(0.1,))
    assert 0.4 < sh["gamma_iso_0.1"] < 0.6, sh
    thr = Dct.Dictionary(torch.cat([eye, -eye]), torch.zeros(32), torch.full((32,), 1.0), torch.cat([eye, -eye]), torch.zeros(16), "16k", 0, kind="jumprelu")
    s2 = PG.gain_for(thr, X, rhos=(0.03, 1.0))
    assert abs(s2["gamma_iso_0.03"] - 1) > 0.05 and abs(s2["gamma_iso_0.03"] - s2["gamma_iso_1.0"]) > 0.05          # a threshold makes the gain depend on the step (jump law: it can exceed 1 near a jump)


def test_titration_end_to_end_on_the_tiny_model(tmp_path):
    """feat_A_tit_s<p> and full_along_U_s<p> run through stage 3 (the interpolated residual is decomposed by the cell's dictionary)."""
    from harness import run as R
    d = yaml.safe_load((ROOT / "configs" / "batch7" / "P66.yaml").read_text())
    base = [c for c in d["cells"] if c["task"] == "people_cities"][0]
    d["cells"] = [{**base, "layer": 1, "sae": {"width": "16k", "l0": 40, "rule": "explicit"}}]
    d["prompt_sets"] = {"people_cities": d["prompt_sets"]["people_cities"]}
    d.update(bootstrap=20, smoke_pairs=5)
    d["directions"].update(estimators=["das8v2_kl_s0"], random_seeds=0)
    cfg = tmp_path / "P66_tiny.yaml"
    cfg.write_text(yaml.safe_dump(d))
    assert R.main(["--config", str(cfg), "--profile", "dev", "--tiny", "--smoke", "--allow-dirty"]) == 0
    import glob
    conds = set()
    for f in glob.glob(str(ROOT / "tests" / "_tiny_runs" / "**" / "*P66*" / "**" / "*.parquet"), recursive=True):
        conds |= set(pd.read_parquet(f, columns=["condition"]).condition)
    assert {"feat_A_tit_s25", "feat_A_tit_s1000", "full_along_U_s1000"} <= conds, sorted(conds)[:10]


def test_analyze_titration_recovers_a_planted_curve(tmp_path):
    """Planted: the true write-back is linear in p; features-only returns 0.4 p at small p and 0.9 p at large p, so capture(p) rises 0.4 -> 0.9."""
    import analyze_titration as at
    rng = np.random.default_rng(0)
    rows = []
    ps = {25: 0.4, 50: 0.45, 100: 0.6, 200: 0.75, 400: 0.9, 800: 0.9, 1000: 0.9}
    for pid in range(30):
        base = rng.normal()
        rows.append(dict(pair_id=pid, condition="clean_B", estimator="none", D=base))
        for e in ("das8v2_kl_s0", "das8v2_kl_s1"):
            for p, c in ps.items():
                tr = 2.0 * p / 100
                nm = lambda pre: ("feat_A_along_U" if p == 100 else f"feat_A_tit_s{p}") if pre else ("full_along_U" if p == 100 else f"full_along_U_s{p}")
                rows.append(dict(pair_id=pid, condition=nm(True), estimator=e, D=base + c * tr))
                rows.append(dict(pair_id=pid, condition=nm(False), estimator=e, D=base + tr))
    d = pd.DataFrame(rows)
    d["task"], d["layer"], d["sae"], d["f_pilot"] = "people_cities", 15, "g", True
    d["logit_A"], d["logit_B"] = d.D, 0.0
    root = tmp_path / "runs" / "P66" / "h"
    root.mkdir(parents=True)
    d.to_parquet(root / "per_pair.parquet")
    sys.argv = ["analyze_titration.py", "--runs", str(tmp_path), "--exps", "P66:g3", "--boot", "30", "--out", str(tmp_path / "o")]
    at.main()
    t = pd.read_csv(tmp_path / "o" / "titration_cells.csv")
    assert abs(t.rise[0] - 0.5) < 1e-6 and abs(t.cap_25[0] - 0.4) < 1e-6 and abs(t.cap_1000[0] - 0.9) < 1e-6


def test_threshold_stats_runs_cpu_only():
    import threshold_stats as ts
    a = types.SimpleNamespace(tiny=False, smoke=False, config="c.yaml", allow_dirty=False)
    assert ts.runner_args(a).cpu_only is True


def _tiny_cfg(tmp_path, exp, conds_u=None, name="tiny", addon=None):
    d = yaml.safe_load((ROOT / "configs" / "batch10" / f"{exp}.yaml").read_text())
    base = [c for c in d["cells"] if c["task"] == "people_cities" and not c["sae"].get("addon")][0]
    sae = {"width": "16k", "l0": 40, "rule": "explicit"}
    if addon:
        sae["addon"] = addon
    d["cells"] = [{**base, "layer": 1, "sae": sae}]
    d["prompt_sets"] = {"people_cities": d["prompt_sets"]["people_cities"]}
    d.update(bootstrap=20, smoke_pairs=5)
    d["directions"].update(estimators=["das8v2_kl_s0"], random_seeds=0)
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.safe_dump(d))
    return p


def _conds(exp):
    import glob
    conds = set()
    for f in glob.glob(str(ROOT / "tests" / "_tiny_runs" / "**" / f"*{exp}*" / "**" / "*.parquet"), recursive=True):
        conds |= set(pd.read_parquet(f, columns=["condition"]).condition)
    return conds


def test_spliced_conditions_end_to_end_on_the_tiny_model(tmp_path):
    """Batch 10: feat_B_zero / feat_A_zero / feat_A_along_U_splice run through stage 3 and are written per pair."""
    from harness import run as R
    cfg = _tiny_cfg(tmp_path, "P79", name="P79_tiny")
    assert R.main(["--config", str(cfg), "--profile", "dev", "--tiny", "--smoke", "--allow-dirty"]) == 0
    assert {"feat_B_zero", "feat_A_zero", "feat_A_along_U_splice", "full_along_U", "clean_B", "full_A"} <= _conds("P79")


def test_feat_steer_conditions_end_to_end_on_the_tiny_model(tmp_path):
    """Batch 10: steer_x<c> and feat_steer_x<c> (the same steered residual through the dictionary, also an add-on one) run through stage 3."""
    from harness import run as R
    cfg = _tiny_cfg(tmp_path, "P81", name="P81_tiny", addon="isot")
    assert R.main(["--config", str(cfg), "--profile", "dev", "--tiny", "--smoke", "--allow-dirty"]) == 0
    assert {"steer_x1", "steer_x0.25", "feat_steer_x1", "feat_steer_x4"} <= _conds("P81")


def test_feat_steer_and_splice_condition_algebra():
    """feat_steer is a steered-residual write (U condition, needs xh_lam); the splice writes x_hat_A's component along U onto x_hat_B."""
    import torch
    from harness import conditions as C
    from harness.config import is_u_condition
    assert is_u_condition("feat_steer_x2") and is_u_condition("feat_A_along_U_splice") and not is_u_condition("feat_B_zero")
    assert C.feat_steer_scale("feat_steer_x0.25") == 0.25 and not C.is_feat_steer("steer_x1")


def test_skip_dictionary_adds_the_affine_skip(tmp_path):
    """SkipDictionary: x_hat = x_hat_inner + x W_skip; W_skip round-trips through params.npz and load_npz_dict returns a SkipDictionary."""
    import torch
    from harness import dicts as Dct
    from harness.sae import decompose
    g = torch.Generator().manual_seed(0)
    d, n = 8, 16
    inner = Dct.Dictionary(torch.randn(n, d, generator=g), torch.zeros(n), torch.zeros(n), torch.randn(n, d, generator=g), torch.zeros(d), "16k", 1, kind="topk", k=3)
    W = torch.randn(d, d, generator=g) * 0.1
    sk = Dct.SkipDictionary(inner, W)
    sk.layer, sk.width = 1, "16k"
    x = torch.randn(5, d, generator=g)
    xh0 = decompose(inner, x)[0]
    xh = decompose(sk, x)[0]
    assert torch.allclose(xh, xh0 + x @ W, atol=1e-5)
    Dct.save_npz_dict(tmp_path / "p.npz", sk)
    back = Dct.load_npz_dict(tmp_path / "p.npz", 1, "16k")
    assert isinstance(back, Dct.SkipDictionary) and torch.allclose(decompose(back, x)[0], xh, atol=1e-5)


def test_topk_trainer_reduces_loss_and_is_seed_dependent():
    import sys
    import torch
    sys.path.insert(0, str(ROOT / "scripts"))
    import train_topk_seeds as TT
    g = torch.Generator().manual_seed(0)
    X = torch.randn(512, 16, generator=g) @ torch.randn(16, 16, generator=g)
    a, sa = TT.train_topk(X, 64, 4, 0, 150, 128, 1e-3, torch.device("cpu"), log_every=1000)
    b, sb = TT.train_topk(X, 64, 4, 1, 150, 128, 1e-3, torch.device("cpu"), log_every=1000)
    assert sa["fvu_train_tail"] < 1.0 and not torch.allclose(a.W_dec, b.W_dec)
    assert a.kind == "topk" and a.k == 4


def test_stein_along_u_gains_on_a_linear_shrinking_map():
    """A dictionary that returns 0.5 x has gain 0.5 along any subspace by every one of the three measures."""
    import sys
    import torch
    sys.path.insert(0, str(ROOT / "scripts"))
    import stein_along_u as SU

    class Half:
        kind = "linear"

        def decompose_rows(self, X, block_latents=None, device=None):
            xh = 0.5 * X.reshape(-1, X.shape[-1]).float()
            return xh, X.reshape(-1, X.shape[-1]).float() - xh, torch.zeros(len(xh))
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2000, 12, generator=g)
    U = torch.linalg.qr(torch.randn(12, 3, generator=g))[0]
    r = SU.along_u_gains(Half(), x, [U], 1.0, lam=1e-6)
    assert abs(r["beta_proj"] - 0.5) < 1e-3 and abs(r["stein_U"] - 0.5) < 1e-2 and abs(r["fd_1.0"] - 0.5) < 1e-3


def test_oom_in_a_cell_skips_it_and_finalize_agrees(tmp_path, monkeypatch):
    """An accelerator OOM that the budget backoff cannot absorb skips the cell (marker + checks record) instead of crashing the worker; --finalize-only then also skips it."""
    from harness import device as dv
    from harness import run as R
    cfg = _tiny_cfg(tmp_path, "P79", name="P79_oom")
    d = yaml.safe_load(cfg.read_text())
    d["cells"] = [d["cells"][0], {**d["cells"][0], "layer": 2, "sae": {"width": "16k", "l0": 53, "rule": "explicit"}}]            # the second cell keeps the run (and the finalize) non-empty
    cfg.write_text(yaml.safe_dump(d))
    orig = R.Runner.materialize

    def boom(self, sp, test, bun, cell, donors):
        if cell.layer == 1:
            raise dv.FakeOOM("CUDA out of memory (test)")
        return orig(self, sp, test, bun, cell, donors)
    monkeypatch.setattr(R.Runner, "materialize", boom)
    assert R.main(["--config", str(cfg), "--profile", "dev", "--tiny", "--smoke", "--allow-dirty"]) == 0
    import glob
    marks = glob.glob(str(ROOT / "tests" / "_tiny_runs" / "**" / "*.oom"), recursive=True)
    assert marks, "no .oom marker written"
    monkeypatch.setattr(R.Runner, "materialize", orig)
    assert R.main(["--config", str(cfg), "--profile", "dev", "--tiny", "--smoke", "--allow-dirty"]) == 0      # the marker keeps the cell skipped
    import os
    for m in marks:
        os.remove(m)


def test_stein_along_u_builds_its_own_generic_rows_end_to_end(tmp_path):
    """P78/P79 have no add-on cells, so no generic-residual cache: the script computes its own small one (tiny model) and writes the table."""
    import sys
    from harness import run as R
    cfg = _tiny_cfg(tmp_path, "P79", name="P79_stein")
    assert R.main(["--config", str(cfg), "--profile", "dev", "--tiny", "--smoke", "--allow-dirty"]) == 0
    sys.path.insert(0, str(ROOT / "scripts"))
    import stein_along_u as SU
    assert SU.main(["--config", str(cfg), "--tiny", "--smoke", "--allow-dirty", "--rows", "50", "--cov-rows", "100"]) == 0
    import glob
    fs = glob.glob(str(ROOT / "tests" / "_tiny_runs" / "TS" / "*" / "stein_along_u.csv"))
    assert fs and {"beta_proj", "stein_U", "fd_0.25", "fd_2.0"} <= set(pd.read_csv(fs[-1]).columns)


def test_trained_steering_conditions_end_to_end_on_the_tiny_model(tmp_path):
    """Batch 11: opt_steer_x<c> (direction inside U trained on the train pairs, cached) and feat_opt_steer_x<c> (through the dictionary) run through stage 3; the direction is a unit vector in span(U)."""
    import glob
    import json
    from harness import run as R
    cfg = _tiny_cfg(tmp_path, "P88", name="P88_tiny", addon="isot")
    assert R.main(["--config", str(cfg), "--profile", "dev", "--tiny", "--smoke", "--allow-dirty"]) == 0
    assert {"steer_x1", "opt_steer_x1", "opt_steer_x0.25", "feat_opt_steer_x1", "feat_opt_steer_x4"} <= _conds("P88")
    infos = sorted(glob.glob(str(ROOT / "tests" / "_tiny_cache" / "steer_opt" / "*" / "info.json")))
    assert infos, "the trained steering direction was not cached"
    info = json.loads(open(infos[-1]).read())
    assert info["k"] == 8 and info["n_train"] >= 2 and -1.0 <= info["cos_to_init"] <= 1.0 + 1e-6
    assert info["train_margin_fit"] >= info["train_margin_init"] - 1e-3, info          # initialised at the mean-difference direction: training does not make the train margin worse


def test_trained_steering_condition_names_and_fit_is_unit_in_the_subspace():
    import torch
    from harness import conditions as C
    from harness.config import is_u_condition
    assert is_u_condition("opt_steer_x2") and is_u_condition("feat_opt_steer_x0.25") and C.is_any_steer("opt_steer_x1")
    assert C.opt_steer_scale("opt_steer_x0.5") == 0.5 and C.feat_opt_steer_scale("feat_opt_steer_x4") == 4.0
    assert not C.is_steer("opt_steer_x1") and not C.is_feat_steer("feat_opt_steer_x1") and not C.is_opt_steer("steer_x1")
    d = 6
    sp = type("S", (), {"x_B": torch.randn(4, d)})()
    v = torch.zeros(d); v[2] = 1.0
    m = torch.randn(4, d)
    out = C.steer_along(sp, v, m, 2.0)
    assert torch.allclose(out - sp.x_B, 2.0 * m.norm(dim=-1, keepdim=True) * v[None, :], atol=1e-5)


def test_verify_cache_flags_a_wiped_cache(tmp_path):
    """--verify-cache: exit 0 while the stage-1/2 caches exist, 3 when they are gone (a fresh node / wiped scratch), so the queue does not trust a stored `done` marker (P78-P81 stage 3, 2026-12-21)."""
    import shutil
    from harness import run as R
    cfg = _tiny_cfg(tmp_path, "P79", name="P79_verify")
    base = ["--config", str(cfg), "--profile", "dev", "--tiny", "--smoke", "--allow-dirty"]
    assert R.main(base) == 0
    assert R.main([*base, "--stage", "1", "--verify-cache"]) == 0 and R.main([*base, "--stage", "2", "--verify-cache"]) == 0
    clean = ROOT / "tests" / "_tiny_cache" / "clean_out"
    bak = clean.with_name("clean_out.bak")
    shutil.move(str(clean), str(bak))
    try:
        assert R.main([*base, "--stage", "1", "--verify-cache"]) == 3
    finally:
        shutil.move(str(bak), str(clean))
    assert R.main([*base, "--stage", "1", "--verify-cache"]) == 0


def test_verify_cache_needs_no_gpu_under_the_server_profile():
    """The queue runs --verify-cache with CUDA_VISIBLE_DEVICES empty under the `server` (cuda) profile: it must pick the CPU, not raise (2026-12-22: every stored marker was ignored)."""
    from types import SimpleNamespace
    from harness import run as R
    from harness.profile import load_profile
    args = SimpleNamespace(tiny=False, dry_run=False, finalize_only=False, cpu_only=False, verify_cache=True)
    assert R.pick_device(load_profile("server"), args).type == "cpu"
