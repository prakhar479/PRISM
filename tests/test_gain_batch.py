"""CPU test of scripts/gain_batch.py on a tiny random Gemma 2: suffix runs, a whole unit, resume, the scheduler."""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
transformers = pytest.importorskip("transformers")
import gain_batch as gb  # noqa: E402


class Tok:
    pad_token_id = 0

    def __init__(self):
        self.v = {}

    def encode(self, s):
        return self(s)["input_ids"]

    def __call__(self, s, add_special_tokens=True):
        ids = [self.v.setdefault(w, len(self.v) + 2) for w in re.findall(r"\s?\w+|\S", s)]
        return {"input_ids": ([1] if add_special_tokens else []) + ids}


def build():
    torch.manual_seed(0)
    cfg = transformers.Gemma2Config(vocab_size=2000, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2,
                                    num_key_value_heads=1, head_dim=16, max_position_embeddings=512, sliding_window=512)
    return transformers.Gemma2ForCausalLM(cfg).eval().requires_grad_(False), Tok()


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", None)                     # no download; generic text is tested below
    monkeypatch.setenv("GAIN_BATCH_NO_GENERIC", "1")
    rng = np.random.default_rng(0)
    w = rng.standard_normal((32, 128)).astype("float32") / 6
    np.savez(tmp_path / "sae.npz", W_enc=w, W_dec=w.T * 1.5, b_enc=np.zeros(128, "float32"), b_dec=np.zeros(32, "float32"), threshold=np.full(128, .1, "float32"))
    gb.PRESETS["tiny"] = dict(model="x/tiny", layers=[1, 2], dtype="float32", tasks=["people_cities", "ioi_control"], sae={"s": f"{tmp_path}::sae.npz"}, build=build)
    yield tmp_path
    del gb.PRESETS["tiny"]


def test_suffix_equals_full_model(tiny):
    m, tok = build()
    ids = [[1, 5, 6, 7, 8], [1, 9, 10]]
    full = gb.Model(m, tok, [torch.device("cpu")])
    want, got = full.run(ids, grab=[1])
    m2, _ = build()
    suf = gb.Model(m2, tok, [torch.device("cpu"), torch.device("cpu")], first=2)
    H = torch.zeros(2, 5, 32)
    H[0], H[1, :3] = got[1][0], got[1][1, :3]
    assert torch.allclose(suf.run(ids, h=H), want, atol=1e-4)
    g = H.clone().requires_grad_(True)
    suf.run(ids, h=g).sum().backward()
    assert g.grad.abs().sum() > 0


def args(out, **kw):
    base = dict(out=str(out), cache=str(out / "cache"), preset="tiny", presets=["tiny"], task="people_cities", layer=1, smoke=True, no_cpu=True, verify=True, n_train=20, n_test=8,
                epochs=1, seeds=2, rank=4, lr=1e-2, poll=.01, bs=4, das_bs=4, grad_bs=4, tasks=["people_cities", "ioi_control"], layers=[1, 2], only=None)
    return argparse.Namespace(**(base | kw))


def test_unit_outputs_identities_and_resume(tiny):
    a = args(tiny / "out")
    gb.prepare(a)
    gb.unit(a)
    d = tiny / "out" / "units" / "tiny__people_cities__L1"
    cells, steps, pairs = pd.read_csv(d / "cells.csv"), pd.read_csv(d / "steps.csv"), pd.read_csv(d / "pairs.csv.gz")
    assert len(cells) == 1 and len(steps) == len(gb.STEPS)
    x = pairs[(pairs.route == "U") & (pairs.p == 1.0)][["rr", "rq", "qq"]].sum()
    s1 = steps[steps.p == 1.0].iloc[0]
    assert s1.fvu_U == pytest.approx(1 - 2 * s1.gain + x.rr / x.qq, rel=1e-6)
    assert {"U_direct", "full_direct", "full", "U", "top5", "fix5", "top100", "fix100", "P", "P_direct"} <= set(pairs.route)
    # editing every latent equals the reconstructed full difference
    gb_full = pairs[pairs.route == "full"].eff.values
    assert np.isfinite(cells.cap_full.iloc[0]) and len(gb_full) == 2 * 8
    stamp = (d / "done").stat().st_mtime_ns
    gb.unit(a)
    assert (d / "done").stat().st_mtime_ns == stamp


def test_scheduler_runs_every_unit(tiny, monkeypatch):
    real = gb.make_pairs                                                    # the random model solves nothing
    monkeypatch.setattr(gb, "make_pairs", lambda R, t, n, s, bs, allow_wrong=False: real(R, t, n, s, bs, allow_wrong=True))
    a = args(tiny / "sched", smoke=False, n_train=20, n_test=8)

    class Done:
        def __init__(self, code):
            self.code = code

        def poll(self):
            return self.code

        def wait(self):
            return self.code

        def kill(self):
            pass

    def child(a_, what, extra, gpu_ids, name, threads):
        kv = dict(zip(extra[::2], extra[1::2]))
        x = argparse.Namespace(**vars(a_))
        x.preset = kv["--preset"]
        if what == "unit":
            x.task, x.layer = kv["--task"], int(kv["--layer"])
        (gb.prepare if what == "prepare" else gb.unit)(x)
        return Done(0)

    monkeypatch.setattr(gb, "child", child)
    assert gb.run_all(a) == 0
    assert len(pd.read_csv(tiny / "sched" / "cells.csv")) == 4
    assert gb.project(a) == 0                                               # the runtime projection reads the timings


def test_generic_text_rows(tiny):
    m, tok = build()
    R = gb.Model(m, tok, [torch.device("cpu")])
    ids = [list(range(2, 34)), list(range(40, 72))]
    with torch.no_grad():
        _, h = R.run(ids, grab=[1])
    m2, _ = build()
    S = gb.Model(m2, tok, [torch.device("cpu")], first=2)

    class Identity:
        name = "id"

        def __call__(self, x):
            return x

    r = gb.generic_rows(args(tiny / "g"), S, dict(ids=ids, H={1: h[1]}), [Identity()], torch.device("cpu"), 1)[0]
    assert r["fvu_generic"] == pytest.approx(0, abs=1e-6) and r["ce_delta"] == pytest.approx(0, abs=1e-5)


def test_analysis_reads_the_outputs(tiny):
    pytest.importorskip("scipy")
    a = args(tiny / "an", n_test=8)
    gb.prepare(a)
    for layer in (1, 2):
        for task in ("people_cities", "ioi_control"):
            gb.unit(args(tiny / "an", layer=layer, task=task))
    sys.argv = ["table2", str(tiny / "an"), "--old", str(tiny / "none")]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "gain_batch"))
    import table2
    table2.main()
    t = pd.read_csv(tiny / "an" / "analysis" / "table2.csv")
    assert {"rule", "gain_effect_weighted", "fvu_diff (fitted)", "fvu_U (fitted)"} <= set(t.predictor)
    assert len(pd.read_csv(tiny / "an" / "analysis" / "latents.csv"))
    assert {"probability", "PCA subspace, all"} <= set(pd.read_csv(tiny / "an" / "analysis" / "robustness.csv").what)
    assert len(pd.read_csv(tiny / "an" / "analysis" / "per_pair.csv"))


@pytest.mark.parametrize("family", ["Gemma3Text", "Qwen3"])
def test_suffix_equals_full_model_other_families(family):
    conf = getattr(transformers, f"{family}Config", None); cls = getattr(transformers, f"{family.replace('Text', '')}ForCausalLM", None)
    if conf is None or cls is None:
        pytest.skip(f"no {family} in this transformers")

    def make():
        torch.manual_seed(0)
        cfg = conf(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=16)
        return cls(cfg).eval().requires_grad_(False)

    ids = [[1, 5, 6, 7, 8], [1, 9, 10]]; cpu = torch.device("cpu")
    want, got = gb.Model(make(), Tok(), [cpu]).run(ids, grab=[1])
    suf = gb.Model(make(), Tok(), [cpu, cpu], first=2)
    H = torch.zeros(2, 5, 32); H[0], H[1, :3] = got[1][0], got[1][1, :3]
    assert torch.allclose(suf.run(ids, h=H), want, atol=1e-4)


def test_gate_comparison():
    row = dict(task="ioi_control", layer=15, dictionary="L15_gemma-3-1b-pt_small", effect_clean=10.0, effect_full=10.0, cap_full=.9,
               share_U=.9, das_val=.9, cap_100=.8, gain_effect_weighted=.7)
    old = pd.DataFrame([row])
    assert all(ok for ok, _, _ in gb.compare(pd.DataFrame([row]), old))
    bad = gb.compare(pd.DataFrame([row | dict(cap_100=.86)]), old)
    assert [kind for ok, kind, _ in bad if not ok] == ["das"]


@pytest.mark.parametrize("variant", ["standard", "topk", "batchtopk", "jumprelu", "matryoshka", "gated"])
def test_suite_sae_matches_the_harness_arithmetic(tmp_path, variant):
    from harness import dict_formats
    torch.manual_seed(1); d, n = 8, 24; r = lambda *s: torch.randn(*s)
    sd = {"standard": {"encoder.weight": r(n, d), "encoder.bias": r(n), "bias": r(d), "decoder.weight": r(d, n)},
          "topk": {"encoder.weight": r(n, d), "encoder.bias": r(n), "b_dec": r(d), "decoder.weight": r(d, n), "k": torch.tensor(4)},
          "batchtopk": {"encoder.weight": r(n, d), "encoder.bias": r(n), "b_dec": r(d), "decoder.weight": r(d, n), "threshold": torch.tensor(.3)},
          "jumprelu": {"W_enc": r(d, n), "b_enc": r(n), "b_dec": r(d), "W_dec": r(n, d), "threshold": r(n).abs()},
          "matryoshka": {"W_enc": r(d, n), "b_enc": r(n), "b_dec": r(d), "W_dec": r(n, d), "threshold": torch.tensor(.3)},
          "gated": {"encoder.weight": r(n, d), "decoder_bias": r(d), "gate_bias": r(n), "r_mag": r(n) * .1, "mag_bias": r(n), "decoder.weight": r(d, n)}}[variant]
    torch.save(sd, tmp_path / "ae.pt")
    ref = dict_formats.from_dictionary_learning([tmp_path / "ae.pt"], variant, 12, "16k", "k")
    x = r(50, d)
    want = ref.decompose_rows(x)[0] if ref.kind != "jumprelu" else None
    mine = gb.DictSAE("s", ref, torch.device("cpu"))
    if want is None:                                                        # JumpReLU: pre * 1[pre > threshold], in the pre-bias form
        pre = x @ ref.W_enc_T.T + ref.b_enc
        want = (torch.relu(pre) * (pre > ref.threshold)) @ ref.W_dec + ref.b_dec
    assert torch.allclose(mine(x), want, atol=1e-4)


def test_natural_unit(tiny):
    gb.PRESETS["tiny"]["tasks"] = ["number_agreement"]
    a = args(tiny / "nat", task="number_agreement", tasks=["number_agreement"], layers=[1])
    gb.prepare(a); gb.unit(a)
    cells = pd.read_csv(tiny / "nat" / "units" / "tiny__number_agreement__L1" / "cells.csv")
    assert {"cap_prob", "pca_cap", "pca_share", "pca_gain_w"} <= set(cells)


def test_every_layer_moves_its_inputs_when_the_model_is_split():
    m, tok = build()
    R = gb.Model(m, tok, [torch.device("cpu"), torch.device("cpu")])
    assert all(len(layer._forward_pre_hooks) == 1 for layer in R.base.layers)


def test_suffix_keeps_mixed_layer_types():
    """Gemma 3 uses different position embeddings for full and sliding layers, chosen by the layer's place in the list."""
    conf = getattr(transformers, "Gemma3TextConfig", None)
    if conf is None:
        pytest.skip("no Gemma 3")
    types = ["sliding_attention", "sliding_attention", "full_attention", "sliding_attention"]

    def make():
        torch.manual_seed(0)
        cfg = conf(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
                   head_dim=16, layer_types=types, sliding_window=512)
        return transformers.Gemma3ForCausalLM(cfg).eval().requires_grad_(False)

    ids = [[1, 5, 6, 7, 8, 11, 12]]; cpu = torch.device("cpu")
    want, got = gb.Model(make(), Tok(), [cpu]).run(ids, grab=[0, 1])
    for first, key in ((1, 0), (2, 1)):
        suf = gb.Model(make(), Tok(), [cpu], first=first)
        assert list(suf.base.config.layer_types) == types[first:]
        assert torch.allclose(suf.run(ids, h=got[key].clone()), want, atol=1e-4)
