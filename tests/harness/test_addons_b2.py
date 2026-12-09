"""Batch-2 add-ons (harness/dicts.py): var / fis / sens / rnd subspaces (predicted and oracle), clin, mlp / cmlp."""
import numpy as np
import pytest
import torch

from harness import dicts as Dct

D, N = 16, 64


@pytest.fixture(scope="module")
def base():
    return Dct.random_dict(D, N, "jumprelu", seed=3, thr=0.3)


def chunks(seed=0, n=3000, d=D):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(d, d, generator=g) / d ** 0.5
    return [(torch.randn(n, d, generator=g) @ A * 2 + 0.5) for _ in range(3)]


def F_psd(seed=1, d=D):
    g = torch.Generator().manual_seed(seed)
    B = torch.randn(d, d, generator=g, dtype=torch.float64)
    return B @ B.T / d


def test_parse_addon_grammar():
    assert Dct.parse_addon("lin")["kind"] == "lin" and Dct.parse_addon("clin")["needs_codes"]
    s = Dct.parse_addon("osens32")
    assert (s["kind"], s["k"], s["oracle"], s["needs_F"]) == ("sens", 32, True, True)
    assert Dct.parse_addon("var8") == {"kind": "var", "k": 8, "oracle": False, "needs_F": False, "needs_codes": False, "draw": 0}
    assert Dct.parse_addon("pcx24")["oracle"] and Dct.parse_addon("cmlp128")["needs_codes"]
    for bad in ("", "sens", "sens0", "xvar8", "mlp", "ovarx", "oclin", "pcx0"):
        with pytest.raises(ValueError):
            Dct.parse_addon(bad)


def test_subspace_choice_variance_vs_sensitivity_on_a_planted_case():
    """Error varies most along e0 (insensitive) and little along e1 (very sensitive): var picks e0, fis and sens pick e1."""
    Cee = torch.diag(torch.tensor([100.0, 1.0] + [0.01] * (D - 2), dtype=torch.float64))
    F = torch.diag(torch.tensor([0.01, 100.0] + [0.01] * (D - 2), dtype=torch.float64))
    pick = lambda kind: int(Dct.error_subspace(kind, 1, Cee, F)[:, 0].abs().argmax())
    assert (pick("var"), pick("fis"), pick("sens")) == (0, 1, 1)
    for kind in ("var", "fis", "sens", "rnd"):
        U = Dct.error_subspace(kind, 5, Cee, F, seed=2)
        assert U.shape == (D, 5) and torch.allclose(U.T @ U, torch.eye(5, dtype=torch.float64), atol=1e-9)
    a, b = Dct.error_subspace("rnd", 3, Cee, F, seed=1), Dct.error_subspace("rnd", 3, Cee, F, seed=2)
    assert not torch.allclose(a, b) and torch.allclose(a, Dct.error_subspace("rnd", 3, Cee, F, seed=1))


@pytest.mark.parametrize("mode", ["var4", "fis4", "sens4", "rnd4", "ovar4", "osens4", "ofis4", "ornd4", "lin", "pcx4"])
def test_addon_keeps_the_decomposition_exact(base, mode):
    """x_hat' + eps' = x for every add-on, and the oracle of a full-rank subspace removes the error entirely."""
    F = F_psd()
    fit = Dct.fit_addon(base, chunks(), mode, F=F, seed=5)
    a = Dct.AddonDict(base, mode, fit["W"], fit.get("c"), fit["info"])
    x = chunks(seed=9, n=500)[0]
    xh, eps, l0 = a.decompose_rows(x)
    assert torch.allclose(xh + eps, x, atol=1e-4)
    if mode.startswith("o") or mode.startswith("pcx"):
        assert fit["c"] is None
    elif mode != "lin":
        assert int(torch.linalg.matrix_rank(fit["W"])) <= 4          # the predictor lives in the k-dim subspace
        assert 0.0 < fit["info"]["r2_predictor"] <= 1.0 and 0.0 < fit["info"]["eps_var_share"] <= 1.0 + 1e-9


def test_full_rank_subspace_equals_lin_and_full_oracle_removes_the_error(base):
    F = F_psd()
    lin = Dct.fit_addon(base, chunks(), "lin")
    full = Dct.fit_addon(base, chunks(), f"var{D}")
    assert torch.allclose(lin["W"], full["W"], atol=1e-4) and torch.allclose(lin["c"], full["c"], atol=1e-4)
    o = Dct.AddonDict(base, f"osens{D}", *[Dct.fit_addon(base, chunks(), f"osens{D}", F=F)[k] for k in ("W", "c")])
    x = chunks(seed=4, n=300)[0]
    _, eps, _ = o.decompose_rows(x)
    assert float(eps.abs().max()) < 1e-4


def test_oracle_variance_subspace_removes_the_top_variance_share(base):
    fit = Dct.fit_addon(base, chunks(), "ovar4")
    a = Dct.AddonDict(base, "ovar4", fit["W"], None, fit["info"])
    x = chunks(seed=11, n=4000)[0]
    _, e0, _ = Dct.decompose(base, x) if hasattr(Dct, "decompose") else __import__("harness.sae", fromlist=["decompose"]).decompose(base, x)
    _, e1, _ = a.decompose_rows(x)
    removed = 1 - float(e1.pow(2).sum() / e0.pow(2).sum())
    assert removed > 0.6 * fit["info"]["eps_var_share"] and removed <= 1.0           # held-out rows, same share up to sampling


def test_sens_and_fis_require_the_fisher(base):
    with pytest.raises(ValueError):
        Dct.fit_addon(base, chunks(), "sens4")
    Dct.fit_addon(base, chunks(), "var4")            # var / rnd do not


def test_clin_equals_an_independent_least_squares_on_the_codes(base):
    xs = chunks(n=4000)
    fit = Dct.fit_addon(base, xs, "clin", lam=1e-9)
    tmp = Dct.AddonDict(base, "clin", torch.zeros(1, 1))
    X = torch.cat(xs)
    Fm = tmp.codes(X).double().numpy()
    _, E, _ = __import__("harness.sae", fromlist=["decompose"]).decompose(base, X)
    A = np.concatenate([Fm, np.ones((len(Fm), 1))], 1)
    sol, *_ = np.linalg.lstsq(A, E.double().numpy(), rcond=None)
    pred_ref = A @ sol
    a = Dct.AddonDict(base, "clin", fit["W"], fit["c"], fit["info"])
    pred = a.addon(X, E).double().numpy()
    # dead / constant codes make the system rank-deficient: compare predictions (identical), not coefficients
    assert np.abs(pred - pred_ref).max() < 5e-3 * max(1.0, np.abs(pred_ref).max())
    assert float(((E.double().numpy() - pred) ** 2).sum()) < float((E.double().numpy() ** 2).sum())


@pytest.mark.parametrize("mode", ["mlp32", "cmlp32"])
def test_mlp_addons_fit_and_stay_exact(base, mode):
    fit = Dct.fit_addon(base, chunks(n=2500), mode, seed=1)
    assert fit["info"]["r2_heldout"] > -0.05 and set(fit["extra"]) == {"b1", "W2", "b2", "scale_in", "scale_out"} | ({"Wl", "cl"} if mode == "mlp32" else set())
    a = Dct.AddonDict(base, mode, fit["W"], fit["c"], fit["info"], fit["extra"])
    x = chunks(seed=8, n=400)[0]
    xh, eps, _ = a.decompose_rows(x)
    assert torch.allclose(xh + eps, x, atol=1e-4)
    a.to_device(torch.device("cpu"))


def test_codes_addons_need_a_jumprelu_base():
    topk = Dct.random_dict(D, N, "topk", seed=1, k=4)
    with pytest.raises(ValueError):
        Dct.AddonDict(topk, "clin", torch.zeros(1, 1))
    Dct.AddonDict(topk, "var4", torch.zeros(D, D), torch.zeros(D))        # predictor-only add-ons work on any base


@pytest.mark.slow
def test_tiny_run_with_batch2_addons_end_to_end(tmp_path):
    """fit_sensitivity (tiny, smoke corpus) then a tiny run whose cells use every new add-on kind; the oracle of the full
    space makes feat_A_errB equal full_A."""
    import sys
    import pandas as pd
    import yaml
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "scripts"))
    import fit_sensitivity as fs
    from harness import run as R
    assert fs.main(["--tiny", "--smoke", "--layers", "1", "--generic", "generic/pile10k_6000x128_skip100.json"]) == 0
    d = yaml.safe_load((root / "configs" / "pilot" / "P4.yaml").read_text())
    modes = ["lin", "var8", "fis8", "sens8", "rnd8", "ovar8", "osens8", "osens64", "clin", "mlp32", "cmlp32"]
    cell = d["cells"][1]
    d["cells"] = [{**d["cells"][0], "layer": 1, "sae": {"width": "16k", "l0": 40, "rule": "explicit"}}] + \
                 [{**d["cells"][0], "layer": 1, "sae": {"width": "16k", "l0": 40, "rule": "explicit", "addon": m}} for m in modes]
    d.update(exp_id="P4", name="tiny_b2", bootstrap=20, smoke_pairs=5, conditions=["feat_A_errB"])
    d["prompt_sets"] = {k: v for k, v in d["prompt_sets"].items() if k == d["cells"][0]["task"]}
    d["directions"].update(ranks=[2], estimators=["das4v2_kl"], random_seeds=2, r_max=2)
    p = tmp_path / "b2.yaml"
    p.write_text(yaml.safe_dump(d))
    assert R.main(["--config", str(p), "--profile", "dev", "--tiny", "--smoke", "--allow-dirty"]) == 0
    run = sorted((root / "tests" / "_tiny_runs" / "P4").glob("*/manifest.json"), key=lambda q: q.stat().st_mtime)[-1].parent
    pp = pd.read_parquet(run / "per_pair.parquet")
    assert {f"__{m}" for m in modes} <= {s[s.index("__"):] for s in set(pp.sae) if "__" in s}
    ref = pp[(pp.condition == "full_A") & pp.sae.str.endswith("__osens64")].set_index("pair_id")
    got = pp[(pp.condition == "feat_A_errB") & pp.sae.str.endswith("__osens64")].set_index("pair_id").loc[ref.index]
    assert np.allclose(ref.logit_A.to_numpy(), got.logit_A.to_numpy(), atol=1e-3)


# --------------------------------------------------------------------------- batch 3 additions
def test_batch3_grammar():
    g = Dct.parse_addon("rnd32s3")
    assert (g["kind"], g["k"], g["draw"], g["oracle"]) == ("rnd", 32, 3, False)
    assert Dct.parse_addon("wsens8")["needs_F"] and Dct.parse_addon("owsens8")["oracle"]
    assert Dct.parse_addon("gain")["kind"] == "gain" and Dct.parse_addon("gaind")["kind"] == "gaind"
    assert Dct.parse_addon("dgain")["kind"] == "dgain" and Dct.parse_addon("mgain")["kind"] == "mgain"
    for bad in ("var8s1", "gain3", "wsens", "rnd8s", "ogain"):
        with pytest.raises(ValueError):
            Dct.parse_addon(bad)


def test_wsens_is_a_psd_objective_and_beats_sens_on_an_unaligned_case():
    """The batch-2 review: sym(C F) is indefinite and can remove NEGATIVE cost; F^1/2 C F^1/2 is PSD. Cost removed by an oracle projection
    P is E[e^T F e] - E[(e - Pe)^T F (e - Pe)] = 2 tr(P C F) - tr(P C P F)."""
    g = torch.Generator().manual_seed(0)
    d = 24
    A, B = torch.randn(d, d, generator=g, dtype=torch.float64), torch.randn(d, d, generator=g, dtype=torch.float64)
    C = (A @ A.T) / d * torch.linspace(5, 0.05, d, dtype=torch.float64)           # an error covariance and a Fisher that do not share axes
    C = 0.5 * (C + C.T) + 1e-3 * torch.eye(d, dtype=torch.float64)
    F = (B @ B.T) / d

    def removed(kind, k):
        P = (lambda U: U @ U.T)(Dct.error_subspace(kind, k, C, F))
        return float(2 * torch.trace(P @ C @ F) - torch.trace(P @ C @ P @ F)) / float(torch.trace(C @ F))
    for k in (2, 8):
        assert removed("wsens", k) > removed("sens", k)
        assert removed("wsens", k) > 0
    assert removed("wsens", d) > 0.999                                            # the full space removes all of it
    ev = torch.linalg.eigvalsh(Dct.error_subspace("wsens", 3, C, F).T @ C @ Dct.error_subspace("wsens", 3, C, F))
    assert float(ev.min()) > 0


def test_gain_addons_recover_a_planted_scale(base):
    """A dictionary whose reconstruction is shrunk by 0.8 about its mean has gain 1.25 on tokens and on differences."""
    class Shrunk:
        W_enc_T, kind = base.W_enc_T, "jumprelu"
        layer, width = 0, "t"
        def decompose_rows(self, X, block_latents=None, device=None):
            x = X.reshape(-1, X.shape[-1]).float()
            m = x.mean(0)
            xh = m + 0.8 * (x - m)
            return xh, x - xh, torch.zeros(len(x), dtype=torch.long)
    xs = chunks(n=4000)
    for mode in ("gain", "gaind", "dgain", "mgain"):
        fit = Dct.fit_addon(Shrunk(), xs, mode)
        assert abs(fit["info"]["gain_token"] - 1.25) < 0.02 and abs(fit["info"]["gain_diff"] - 1.25) < 0.02
        a = Dct.AddonDict(Shrunk(), mode, fit["W"], fit["c"], fit["info"])
        x = chunks(seed=5, n=800)[0]
        xh, eps, _ = a.decompose_rows(x)
        assert torch.allclose(xh + eps, x, atol=1e-4)
        assert float(eps.pow(2).mean()) < 0.05 * float((x - x.mean(0)).pow(2).mean())        # the shrunken error is (almost) gone


def test_clin_matches_the_reference_after_the_host_solve(base):
    xs = chunks(n=3000)
    fit = Dct.fit_addon(base, xs, "clin", lam=1e-9)
    a = Dct.AddonDict(base, "clin", fit["W"], fit["c"], fit["info"])
    X = torch.cat(xs)
    _, E, _ = __import__("harness.sae", fromlist=["decompose"]).decompose(base, X)
    assert float((E - a.addon(X, E)).pow(2).sum()) < float(E.pow(2).sum())


def test_mlp_with_linear_skip_is_at_least_as_good_as_lin(base):
    xs = chunks(n=3000)
    lin = Dct.fit_addon(base, xs, "lin")
    mlp = Dct.fit_addon(base, chunks(n=3000), "mlp32", seed=1)
    assert mlp["info"].get("linear_skip") and "Wl" in mlp["extra"]
    X = torch.cat(chunks(seed=9, n=1500))
    _, E, _ = __import__("harness.sae", fromlist=["decompose"]).decompose(base, X)
    a_lin = Dct.AddonDict(base, "lin", lin["W"], lin["c"], lin["info"])
    a_mlp = Dct.AddonDict(base, "mlp32", mlp["W"], mlp["c"], mlp["info"], mlp["extra"])
    e_lin, e_mlp = float((E - a_lin.addon(X, E)).pow(2).sum()), float((E - a_mlp.addon(X, E)).pow(2).sum())
    assert e_mlp <= 1.05 * e_lin


def test_pca_dictionary_is_the_rank_r_projection(tmp_path):
    """scripts/fit_pca_dict.py: the stored dictionary reconstructs mean + (x - mean) U U^T and its FVU equals 1 - explained share."""
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "scripts"))
    import fit_pca_dict as fp
    import json
    assert fp.main(["--tiny", "--layers", "1", "--ranks", "8", "32", "--prefix", "pca_unit"]) == 0
    from harness.sae import decompose
    cache = root / "tests" / "_tiny_cache"
    outs = {}
    for r in (8, 32):
        did = Dct.DictId(1, "16k", 0, repo="", revision=None, source="trained", name=f"pca_unit_L1_r{r}", arch="npz")
        sae = Dct.load_trained(cache, did)
        info = json.loads((Dct.trained_dir(cache, did.name) / "info.json").read_text())
        x = torch.randn(500, sae.W_dec.shape[1]) * 3 + 1.0
        xh, eps, l0 = decompose(sae, x)
        U = sae.W_dec.T                                           # [d, r], orthonormal columns
        m = sae.b_dec
        assert torch.allclose(xh, m + (x - m) @ U @ U.T, atol=1e-3) and torch.allclose(U.T @ U, torch.eye(r), atol=1e-4)
        assert int(l0.min()) == r and 0.0 < info["fvu_generic"] < 1.0
        outs[r] = info["fvu_generic"]
    assert outs[32] < outs[8]                                      # more components explain more


# --------------------------------------------------------------------------- batch 5: out-of-memory safety
def test_fit_addon_safe_falls_back_to_the_cpu_on_oom(base, monkeypatch):
    """A (fake) CUDA OOM during the add-on fit refits on the CPU with a fresh chunk stream, and returns the same map as a direct CPU fit."""
    from harness.device import FakeOOM
    real = Dct.fit_addon
    seen = []

    def flaky(b, chunks, mode, **kw):
        dev = kw.get("device")
        seen.append(str(dev))
        if str(dev) != "cpu":
            next(iter(chunks))                      # consume part of the stream first, as a real failure would
            raise FakeOOM("CUDA out of memory. Tried to allocate 2.00 GiB")
        return real(b, chunks, mode, **kw)
    monkeypatch.setattr(Dct, "fit_addon", flaky)
    moved = []
    monkeypatch.setattr(base, "to_device", lambda d: moved.append(str(d)) or base, raising=False)
    made = []
    def mk():
        made.append(1)
        return chunks(n=2000)
    fit = Dct.fit_addon_safe(base, mk, "gain", device="fake-cuda")
    assert seen == ["fake-cuda", "cpu"] and len(made) == 2 and moved[-1] == "fake-cuda"      # the base goes back to the original device
    assert abs(fit["info"]["gain_token"] - real(base, chunks(n=2000), "gain")["info"]["gain_token"]) < 1e-9
    # a non-OOM error is not swallowed; neither is an OOM already on the CPU
    def boom(*a, **k):
        raise ValueError("bad")
    monkeypatch.setattr(Dct, "fit_addon", boom)
    with pytest.raises(ValueError):
        Dct.fit_addon_safe(base, mk, "gain", device="fake-cuda")


# --------------------------------------------------------------------------- batch 5: information or calibration?
def test_batch5_grammar():
    assert Dct.parse_addon("rlin")["kind"] == "rlin" and not Dct.parse_addon("rlin")["needs_codes"]
    assert Dct.parse_addon("linxh")["kind"] == "linxh" and not Dct.parse_addon("linxh")["needs_codes"]
    assert Dct.parse_addon("slin")["kind"] == "slin" and Dct.parse_addon("slin")["needs_codes"]
    z = Dct.parse_addon("zlin")
    assert z["kind"] == "zlin" and z["needs_codes"]
    t = Dct.parse_addon("thr50")
    assert (t["kind"], t["k"], t["needs_codes"]) == ("thr", 50, True)
    for bad in ("thr101", "thr", "thrx", "zlin3"):
        with pytest.raises(ValueError):
            Dct.parse_addon(bad)


def test_thr_addon_decodes_the_subthreshold_part_and_linxh_reads_only_the_reconstruction(base):
    from harness.sae import decompose
    X = torch.cat(chunks(seed=4, n=600))
    xh, eps, _ = decompose(base, X)
    # thr100 is the dictionary itself, thr0 is the ReLU decode of the same encoder
    a100 = Dct.AddonDict(base, "thr100", torch.zeros(1, 1), None, {})
    assert float(a100.addon(X, eps).abs().max()) == 0.0
    a0 = Dct.AddonDict(base, "thr0", torch.zeros(1, 1), None, {})
    z = X @ base.W_enc_T.T + base.b_enc
    relu_dec = torch.relu(z) @ base.W_dec + base.b_dec
    assert torch.allclose(xh + a0.addon(X, eps), relu_dec, atol=1e-3)
    # linxh and zlin fit and do not increase the fit error
    xs = chunks(n=3000)
    err = lambda mode: float((eps - Dct.AddonDict(base, mode, *(lambda f: (f["W"], f["c"], f["info"]))(Dct.fit_addon(base, xs, mode))).addon(X, eps)).pow(2).sum())
    e0 = float(eps.pow(2).sum())
    for mode in ("lin", "linxh", "zlin"):
        assert err(mode) <= 1.02 * e0, mode
    assert err("linxh") < e0                           # (which of lin / linxh is better depends on the dictionary: on a random one linxh wins)


def test_rlin_is_a_random_map_of_lins_norm_with_lins_mean_correction(base):
    xs = chunks(n=3000)
    lin = Dct.fit_addon(base, xs, "lin")
    r = Dct.fit_addon(base, chunks(n=3000), "rlin", seed=3)
    assert abs(float(r["W"].norm()) - float(lin["W"].norm())) < 1e-3 * float(lin["W"].norm())
    assert float((r["W"] - lin["W"]).norm()) > 0.5 * float(lin["W"].norm())                       # not lin
    X = torch.cat(chunks(seed=8, n=1000))
    from harness.sae import decompose
    _, eps, _ = decompose(base, X)
    a_l, a_r = (Dct.AddonDict(base, m, f["W"], f["c"], f["info"]) for m, f in (("lin", lin), ("rlin", r)))
    assert torch.allclose(a_l.addon(X, eps).mean(0), a_r.addon(X, eps).mean(0), atol=0.5)          # same mean correction
    assert float((eps - a_r.addon(X, eps)).pow(2).sum()) > float((eps - a_l.addon(X, eps)).pow(2).sum())    # an unfitted map repairs less


def test_zlin_is_lin_and_slin_reads_only_the_subthreshold_part(base):
    """z = x W_enc + b is affine in x: with a full-rank encoder and a ridge, zlin predicts what lin predicts. slin reads only z 1[0 < z <= thr]: a different (weaker) feature set."""
    from harness.sae import decompose
    X = torch.cat(chunks(seed=6, n=800))
    xs = chunks(n=3000)
    e = {}
    _, eps, _ = decompose(base, X)
    for mode in ("lin", "zlin", "slin"):
        f = Dct.fit_addon(base, xs, mode)
        a = Dct.AddonDict(base, mode, f["W"], f["c"], f["info"])
        e[mode] = float((eps - a.addon(X, eps)).pow(2).sum())
    n_sub = float(Dct.AddonDict(base, "slin", torch.zeros(1, 1), None, {}).subacts(X).abs().sum())
    assert n_sub > 0 and e["slin"] != e["lin"]
    e0 = float(eps.pow(2).sum())
    assert e["lin"] < e0 and e["zlin"] < e0                                                     # both read (an affine function of) x


def test_linr_plin_grammar_and_semantics(base):
    for m, kind, k in (("linr8", "linr", 8), ("linr256", "linr", 256), ("plin", "plin", 0)):
        p = Dct.parse_addon(m)
        assert (p["kind"], p["k"], p["needs_codes"]) == (kind, k, False)
    for bad in ("linr0", "linr", "linrx", "plin3"):
        with pytest.raises(ValueError):
            Dct.parse_addon(bad)
    xs = chunks(n=3000)
    lin = Dct.fit_addon(base, xs, "lin")
    d = lin["W"].shape[0]
    full = Dct.fit_addon(base, chunks(n=3000), f"linr{d}")
    assert torch.allclose(full["W"], lin["W"], atol=1e-4)                                  # full rank = lin
    r2 = Dct.fit_addon(base, chunks(n=3000), "linr2")
    assert int(torch.linalg.matrix_rank(r2["W"], atol=1e-5)) == 2 and 0 < r2["info"]["energy_kept"] < 1
    X = torch.cat(chunks(seed=9, n=800))
    from harness.sae import decompose
    _, eps, _ = decompose(base, X)
    a_l = Dct.AddonDict(base, "lin", lin["W"], lin["c"], lin["info"])
    a_p = Dct.AddonDict(base, "plin", lin["W"], lin["c"], lin["info"])
    shifted = torch.roll(X, 37, 0) @ lin["W"] + lin["c"]
    assert torch.allclose(a_p.addon(X, eps), shifted, atol=1e-5)
    assert float((eps - a_p.addon(X, eps)).pow(2).sum()) > float((eps - a_l.addon(X, eps)).pow(2).sum())      # decoupled x repairs less than the aligned x


def test_iso_and_nslin(base):
    for m, kind in (("iso", "iso"), ("nslin", "nslin")):
        p = Dct.parse_addon(m)
        assert p["kind"] == kind and p["needs_codes"] == (m == "nslin")
    lin = Dct.fit_addon(base, chunks(n=3000), "lin")
    iso = Dct.fit_addon(base, chunks(n=3000), "iso")
    d = lin["W"].shape[0]
    assert torch.allclose(iso["W"], iso["info"]["alpha"] * torch.eye(d), atol=1e-6)
    isot = Dct.fit_addon(base, chunks(n=3000), "isot")
    assert abs(isot["info"]["alpha"] - float(torch.trace(lin["W"])) / d) < 1e-5
    Xc = torch.cat(chunks(n=3000)); from harness.sae import decompose
    _, ee, _ = decompose(base, Xc)
    mse = lambda al: float(((ee - ee.mean(0) - al * (Xc - Xc.mean(0))) ** 2).sum())      # scalar least squares (reg ~ 0 here): alpha is the minimiser
    a0 = iso["info"]["alpha"]
    assert mse(a0) <= mse(a0 + 0.05) + 1e-3 and mse(a0) <= mse(a0 - 0.05) + 1e-3
    ns = Dct.fit_addon(base, chunks(n=3000), "nslin")
    A = Dct.AddonDict(base, "nslin", ns["W"], ns["c"], ns["info"])
    X = torch.cat(chunks(seed=3, n=500))
    z = X @ base.W_enc_T.T + base.b_enc
    assert torch.allclose(A.negacts(X), torch.relu(-z), atol=1e-5)
    from harness.sae import decompose
    _, eps, _ = decompose(base, X)
    assert A.addon(X, eps).shape == X.shape and float((eps - A.addon(X, eps)).pow(2).sum()) < 1.02 * float(eps.pow(2).sum())


def test_band_controls(base):
    X = torch.cat(chunks(seed=4, n=500))
    z = X @ base.W_enc_T.T + base.b_enc
    th = base.threshold
    for m in ("mslin", "nrslin", "fslin"):
        assert Dct.parse_addon(m)["needs_codes"]
    fit = Dct.fit_addon(base, chunks(n=3000), "mslin")
    A = Dct.AddonDict(base, "mslin", fit["W"], fit["c"], fit["info"])
    assert torch.allclose(A.bandacts(X, "mslin"), z * ((z < 0) & (z >= -th)), atol=1e-5)
    near, far, sub = A.bandacts(X, "nrslin"), A.bandacts(X, "fslin"), A.subacts(X)
    assert torch.allclose(near + far, sub, atol=1e-5)


def test_random_half_controls(base):
    X = torch.cat(chunks(seed=6, n=400))
    fit = Dct.fit_addon(base, chunks(n=3000), "hslin")
    A = Dct.AddonDict(base, "hslin", fit["W"], fit["c"], fit["info"])
    h, h2, sub = A.bandacts(X, "hslin"), A.bandacts(X, "h2slin"), A.subacts(X)
    assert torch.allclose(h + h2, sub, atol=1e-5) and float(h.abs().sum()) > 0 and float(h2.abs().sum()) > 0
    assert torch.equal(h, A.bandacts(X, "hslin"))                   # the half is fixed


@pytest.mark.parametrize("kind", ["slin", "mslin", "nrslin", "fslin", "hslin", "h2slin", "iso", "isot"])
def test_every_batch7_addon_fits_applies_and_decomposes(base, kind):
    """Box-7 regression: hslin / h2slin were missing from the code-ridge branch, fell through to the MLP path and came back with no bias (AttributeError in stage 2)."""
    from harness.sae import decompose
    fit = Dct.fit_addon(base, chunks(n=3000), kind)
    assert fit["c"] is not None and fit["W"].shape == (base.W_enc_T.shape[1],) * 2 and "extra" not in fit or not fit.get("extra")
    A = Dct.AddonDict(base, kind, fit["W"], fit["c"], fit["info"])
    X = torch.cat(chunks(seed=8, n=300))
    xh, eps, l0 = decompose(A, X)
    assert torch.isfinite(xh).all() and xh.shape == X.shape
    assert Dct.parse_addon(kind)["kind"] == kind
