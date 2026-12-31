#!/usr/bin/env python3
"""Effective-step batch: Gemma 3 1B, Gemma 2 2B, Qwen3 1.7B and Gemma 2 9B, with the added baselines.

    python scripts/gain_batch.py run    --out OUT               # everything: prepare, then all units on all GPUs + CPU
    python scripts/gain_batch.py run    --out OUT --smoke       # one tiny unit per model; prints minutes per unit
    python scripts/gain_batch.py check                          # downloads, licences, disk, GPUs

A unit is one (model, task, layer). Patching the output of layer L only needs the layers after L, so each unit caches
nothing but hidden states and loads only those layers. Finished units are skipped on restart.

Per unit: rank-8 DAS subspace (3 seeds, orthonormal start), direct and SAE-routed effects at 13 step sizes along U,
the full difference, latent edits chosen by gradient attribution, latent sets chosen WITHOUT gradients on the training
pairs, path gradients per pair, and reconstruction errors of the difference (whole and inside U).

PREDICTION (written before any run of this script; docs/GAIN_BATCH_PLAN.md): E_sae(p) = g(gamma_w * p), with g the
direct response and gamma_w = <G, r_p> / <G, p u>, G the gradient averaged over t in {.1,.3,.5,.7,.9}.
"""
import argparse
import copy
import fcntl
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gain_sweep import STEPS, TASKS, SAE, make_pairs, place, score  # noqa: E402  (tasks, SAE formats, pair rules)

PATH_T = (.02, .1, .3, .5, .7, .9)      # .02 = gradient at the start; the other five are averaged into G
KS = (5, 20, 100)
TL = list(TASKS)
GS2 = "google/gemma-scope-2-1b-pt::resid_post_all/layer_{L}_width_16k_l0_%s/params.safetensors"
QW = "Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_%d::layer{L}.sae.pt:%d"

PRESETS = {
    "gemma3": dict(model="google/gemma-3-1b-pt", layers=[4, 10, 13, 15, 17, 22], dtype="float32", tasks=TL, grad_bs=16,
                   sae={"small": GS2 % "small", "big": GS2 % "big"}),
    "gemma2": dict(model="google/gemma-2-2b", layers=[6, 12, 18, 24], dtype="bfloat16", tasks=TL, grad_bs=8,
                   # the files of the earlier sweeps (their average L0 per layer)
                   sae={"16k": "fixed:google/gemma-scope-2b-pt-res:16k:6=70,12=82,18=74,24=73",
                        "65k": "fixed:google/gemma-scope-2b-pt-res:65k:6=56,12=72,18=64,24=63"}),
    "qwen": dict(model="Qwen/Qwen3-1.7B-Base", layers=[4, 8, 12, 16, 20, 24], dtype="float16", tasks=TL, grad_bs=16,
                 sae={"k50": QW % (50, 50), "k100": QW % (100, 100)}),
    # sparser = released L0 closest to 35, denser = closest to 100 (Gemma Scope's "canonical" rule), fixed in advance
    "gemma9": dict(model="google/gemma-2-9b", layers=[9, 20, 31], dtype="bfloat16", tasks=TL, grad_bs=4,
                   sae={"16k_sp": "fixed:google/gemma-scope-9b-pt-res:16k:9=28,20=36,31=35",
                        "16k_de": "fixed:google/gemma-scope-9b-pt-res:16k:9=100,20=68,31=114"}),
}
# the 14 16k SAEs of the architecture suite (configs/dict_registry.yaml), split so that one half fits on a card
for half, l0s in (("sp", dict(standard="l054", topk="l040", batchtopk="l040", jumprelu="l040", matryoshka="l040", gated="l051", p_anneal="l054")),
                  ("de", dict(standard="l0106", topk="l080", batchtopk="l080", jumprelu="l080", matryoshka="l080", gated="l083", p_anneal="l083"))):
    PRESETS[f"suite_{half}"] = dict(model="google/gemma-2-2b", layers=[12], dtype="bfloat16", tasks=TL, grad_bs=8,
                                    sae={f"sb_{a}_16k_L12_{v}": f"registry:sb_{a}_16k_L12_{v}" for a, v in l0s.items()})
# natural sentences (harness/natural.py), run after everything else
NATURAL = ["country_capital", "number_agreement"]
for pre in ("gemma2", "qwen", "gemma3"):
    PRESETS[f"nat_{pre}"] = dict(PRESETS[pre], tasks=NATURAL)
MAIN = ["gemma9", "suite_sp", "suite_de", "gemma2", "qwen", "gemma3"]
NAT = ["nat_gemma2", "nat_qwen", "nat_gemma3"]


def gpus_needed(preset, layer):
    """Gemma 2 9B in 16 bit: about 0.4 GB per layer plus 1.8 GB for the head, on 10.4 GB cards."""
    if preset != "gemma9":
        return 1
    return 2 if (41 - layer) * .4 + 1.8 > 7.5 else 1


def log(*x):
    print(time.strftime("%T"), *x, flush=True)


def scratch_dir(path):
    tmp = path.parent / f"{path.name}.{os.getpid()}.tmp"; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    return tmp


# ---------------------------------------------------------------- SAE files
def resolve_sae(spec, layer):
    """'gemmascope:REPO:WIDTH:TARGET' -> the released folder whose average L0 is closest to TARGET."""
    if spec.startswith("registry:"):
        return spec
    if spec.startswith("fixed:"):
        _, repo, width, table = spec.split(":")
        l0 = dict(x.split("=") for x in table.split(","))[str(layer)]
        return f"{repo}::layer_{layer}/width_{width}/average_l0_{l0}/params.npz"
    if not spec.startswith("gemmascope:"):
        return spec
    _, repo, width, target = spec.split(":")
    from huggingface_hub import list_repo_files
    pat = re.compile(rf"layer_{layer}/width_{width}/average_l0_(\d+)/params\.npz$")
    found = sorted(int(m[1]) for f in list_repo_files(repo) if (m := pat.match(f)))
    if not found:
        sys.exit(f"no SAE in {repo} for layer {layer} width {width}")
    l0 = min(found, key=lambda v: (abs(v - int(target)), v))
    return f"{repo}::layer_{layer}/width_{width}/average_l0_{l0}/params.npz"


class DictSAE:
    """A harness.dicts.Dictionary (the architecture suite) with the encode / decode used here."""

    def __init__(self, name, d, device):
        self.name, self.kind, self.k = name, d.kind, d.k
        f = lambda x: None if x is None else x.float().to(device)
        self.We, self.be, self.th = f(d.W_enc_T).T, f(d.b_enc), f(d.threshold)
        self.Wd, self.bd = f(d.W_dec), f(d.b_dec)
        self.ms, self.bm = f(d.mag_scale), f(d.b_mag)

    def encode(self, x):
        z = x @ self.We
        if self.kind == "topk":
            v, i = torch.relu(z + self.be).topk(int(self.k), -1)
            return torch.zeros_like(z).scatter_(-1, i, v)
        if self.kind == "gated":
            return (z + self.be > 0) * torch.relu(self.ms * z + self.bm)
        z = z + self.be
        return torch.relu(z) * (z > self.th)

    def decode(self, f):
        return f @ self.Wd + self.bd

    def __call__(self, x):
        return self.decode(self.encode(x))


def registry_entry(key):
    import yaml
    reg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "dict_registry.yaml").read_text())
    return reg["dictionaries"][key]


def load_sae(name, spec, layer, d_model, device):
    if not spec.startswith("registry:"):
        return SAE(f"{name}={spec}", layer, d_model, device)
    from huggingface_hub import hf_hub_download
    from harness import dict_formats
    key = spec.split(":", 1)[1]; e = registry_entry(key)
    paths = [Path(hf_hub_download(e["repo"], f, revision=e["revision"])) for f in e["files"]]
    return DictSAE(name, dict_formats.from_dictionary_learning(paths, e["arch"][3:], layer, e["width"], key), device)


# ---------------------------------------------------------------- model
def load_model(preset, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfg = PRESETS[preset]
    if preset == "tiny":
        return cfg["build"]()
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    try:
        m = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=dtype, low_cpu_mem_usage=True)
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(cfg["model"], torch_dtype=dtype, low_cpu_mem_usage=True)
    return m.eval().requires_grad_(False), tok


def _to(x, d):
    if torch.is_tensor(x):
        return x.to(d)
    if isinstance(x, (tuple, list)):
        return type(x)(_to(v, d) for v in x)
    return x


class Model:
    """The layers from `first` on, spread over `devices`. run(h=...) feeds a cached hidden state into layer `first`."""

    def __init__(self, m, tok, devices, first=0):
        self.m, self.tok, self.first = m, tok, first
        self.base = m.model
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
        layers = list(self.base.layers)[first:]
        self.base.layers = torch.nn.ModuleList(layers)
        if first:                                                           # Transformers reads layer types by list position
            cfg = copy.deepcopy(self.base.config)
            if getattr(cfg, "layer_types", None):
                cfg.layer_types = list(cfg.layer_types)[first:]
            cfg.num_hidden_layers = len(layers)
            self.base.config = cfg
        self.dev = devices[0]; self.end = devices[-1]; self.h = None
        if len(devices) == 2:                                               # the last card also holds the head
            k = len(layers) - int(round(len(layers) * .44))
            chunks = [np.arange(k), np.arange(k, len(layers))]
        else:
            chunks = np.array_split(np.arange(len(layers)), len(devices))
        emb = getattr(self.base, "embed_tokens", None)
        if emb is not None and self.dev != self.end and m.lm_head.weight is emb.weight:   # untie: the two live on different cards
            m.lm_head.weight = torch.nn.Parameter(emb.weight.detach().clone(), requires_grad=False)
        for d, ch in zip(devices, chunks):
            for i in ch:
                layers[i].to(d)
                if len(devices) > 1:                                        # the loop hands every layer masks from the first card
                    layers[i].register_forward_pre_hook(self._move(d), with_kwargs=True)
        for name, mod in self.base.named_children():
            if name != "layers" and not (first and name == "embed_tokens"):    # a suffix model never embeds
                mod.to(self.end if name == "norm" else self.dev)
        m.lm_head.to(self.end)
        if first:
            layers[0].register_forward_pre_hook(self._inject, with_kwargs=True)

    @staticmethod
    def _move(d):
        def hook(_, args, kwargs):
            return _to(args, d), {k: _to(v, d) for k, v in kwargs.items()}
        return hook

    def _inject(self, _, args, kwargs):
        if args:
            return (self.h.to(args[0].dtype),) + tuple(args[1:]), kwargs
        kwargs["hidden_states"] = self.h.to(kwargs["hidden_states"].dtype)
        return args, kwargs

    def batch(self, ids):
        n = max(map(len, ids)); t = torch.full((len(ids), n), self.pad); m = torch.zeros_like(t)
        for i, s in enumerate(ids):
            t[i, :len(s)] = torch.tensor(s); m[i, :len(s)] = 1
        return t.to(self.dev), m.to(self.dev), torch.tensor([len(s) - 1 for s in ids])

    def run(self, ids, h=None, grab=()):
        """Last-token logits (float32, on self.dev). h: hidden state entering layer `first` (padded). grab: layer outputs."""
        t, mask, last = self.batch(ids); got = {}; hooks = []
        for L in grab:
            hooks.append(self.base.layers[L - self.first].register_forward_hook(
                lambda _, __, o, L=L: got.__setitem__(L, (o[0] if isinstance(o, tuple) else o).detach().float().cpu())))
        try:
            if h is None:
                assert not self.first, "a suffix model needs the cached hidden state"
                out = self.base(input_ids=t, attention_mask=mask, use_cache=False).last_hidden_state
            else:
                self.h = h
                out = self.base(inputs_embeds=h.to(self.m.lm_head.weight.dtype), attention_mask=mask, use_cache=False).last_hidden_state
        finally:
            for k in hooks:
                k.remove()
        lg = self.m.lm_head(out[torch.arange(len(ids), device=out.device), last.to(out.device)].to(self.end)).float()
        return (lg.to(self.dev), got) if grab else lg.to(self.dev)


class Patcher:
    """Runs of prompt B with something added to the output of the patched layer."""

    def __init__(self, R, d):
        self.R, self.d = R, d

    def __call__(self, P, add=None):
        n = max(len(p["B"]) for p in P); H = torch.zeros(len(P), n, self.d)
        for j, p in enumerate(P):
            H[j, :len(p["B"])] = p["H"]
        H = H.to(self.R.dev)
        if add is not None:
            H = H + add.to(self.R.dev)
        return self.R.run([p["B"] for p in P], h=H)


# ---------------------------------------------------------------- stage A: pairs and cached states
def single_token_countries(tok, countries, seed=0):
    """Countries whose capital is one token, shuffled, so that the train / test split by country keeps enough of both."""
    keep = [(c, k) for c, k in countries if len(tok.encode(f"The capital of {c} is {k}")) == len(tok.encode(f"The capital of {c} is")) + 1]
    random.Random(seed).shuffle(keep)
    return tuple(keep)


def natural_pairs(R, task, n_train, n_test, bs, allow_wrong=False):
    """harness/natural.py pairs (disjoint train and test pools) that the model answers correctly on both prompts."""
    from harness import natural
    if task == "country_capital":
        keep = single_token_countries(R.tok, natural.COUNTRIES)
        if len(keep) >= 20:
            log(f"  {len(keep)} of {len(natural.COUNTRIES)} countries have a one-token capital")
            natural.COUNTRIES = keep
    want = {"train": n_train, "test": n_test}; got = {"train": [], "test": []}
    rows = natural.build_candidates(task, R.tok, n_train=n_train, n_test=n_test)
    for split in got:
        cand = [r for r in rows if r["split"] == split]
        for i in range(0, len(cand), bs):
            if len(got[split]) >= want[split]:
                break
            P = [dict(A=r["clean_ids"], B=r["corrupt_ids"], a=r["ans_A"], b=r["ans_B"], first=r["first_diff"], train=split == "train") for r in cand[i:i + bs]]
            with torch.no_grad():
                ta = R.run([p["A"] for p in P]).argmax(-1).tolist(); tb = R.run([p["B"] for p in P]).argmax(-1).tolist()
            got[split] += [p for p, u, v in zip(P, ta, tb) if allow_wrong or (u == p["a"] and v == p["b"])]
        got[split] = got[split][:want[split]]
    return got["train"], got["test"], len(rows)


def prepare(a):
    cfg = PRESETS[a.preset]; out = Path(a.cache) / a.preset
    out.mkdir(parents=True, exist_ok=True)
    todo = [t for t in a.tasks if not (out / f"{t}.pt").exists()]
    generic = out / "generic.pt"
    if not todo and generic.exists():
        return
    devs = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())] or [torch.device("cpu")]
    dtype = getattr(torch, cfg["dtype"]) if devs[0].type == "cuda" else torch.float32
    m, tok = load_model(a.preset, dtype)
    R = Model(m, tok, devs)
    layers = a.layers
    for task in todo:
        t0 = time.time()
        if task in NATURAL:
            train, test, tried = natural_pairs(R, task, a.n_train, a.n_test, a.bs, allow_wrong=a.smoke)
            pairs, enough = train + test, len(train) >= min(100, a.n_train) and len(test) >= min(50, a.n_test)
            log(f"{a.preset} {task}: {len(train)} train and {len(test)} test pairs kept of {tried} candidates")
        else:
            pairs, tried = make_pairs(R, task, a.n_train + a.n_test, 0, a.bs, allow_wrong=a.smoke)
            for i, p in enumerate(pairs):
                p["train"] = i < a.n_train
            enough = len(pairs) >= a.n_train + a.n_test
            log(f"{a.preset} {task}: {len(pairs)} pairs kept of {tried} tried")
        if not enough:
            log(f"  SKIPPED {task}: the model does not solve enough prompts"); torch.save(None, out / f"{task}.pt"); continue
        for i in range(0, len(pairs), a.bs):
            P = pairs[i:i + a.bs]
            with torch.no_grad():
                la, ha = R.run([p["A"] for p in P], grab=layers); lb, hb = R.run([p["B"] for p in P], grab=layers)
            if not (torch.isfinite(la).all() and torch.isfinite(lb).all()):
                sys.exit(f"{a.preset}: non-finite logits in {cfg['dtype']}")
            for j, p in enumerate(P):
                n = len(p["B"]); p["la"], p["lb"] = la[j].cpu().clone(), lb[j].cpu().clone()
                p["clean"] = [float(la[j, p["a"]] - la[j, p["b"]]), float(lb[j, p["a"]] - lb[j, p["b"]])]
                p["xa"] = {L: ha[L][j, p["first"]:n].clone() for L in layers}
                p["H"] = {L: hb[L][j, :n].clone() for L in layers}
        torch.save(pairs, out / f"{task}.tmp"); os.replace(out / f"{task}.tmp", out / f"{task}.pt")
        log(f"  cached in {time.time() - t0:.0f} s")
    if not generic.exists():
        rows = []
        try:
            from datasets import load_dataset
            texts = load_dataset("NeelNanda/pile-10k", split="train")["text"]
            for s in texts:
                ids = tok(s)["input_ids"][:128]
                if len(ids) == 128:
                    rows.append(ids)
                if len(rows) == (8 if a.smoke else 64):
                    break
        except Exception as e:  # noqa: BLE001
            if not os.environ.get("GAIN_BATCH_NO_GENERIC"):
                sys.exit(f"no generic text ({type(e).__name__}: {e}); two baselines need it (GAIN_BATCH_NO_GENERIC=1 to go without)")
            log("  WARNING no generic text; generic FVU and CE columns will be empty")
        hs = {L: [] for L in layers}
        for i in range(0, len(rows), a.grad_bs):
            with torch.no_grad():
                _, h = R.run(rows[i:i + a.grad_bs], grab=layers)
            for L in layers:
                hs[L].append(h[L])
        torch.save(dict(ids=rows, H={L: torch.cat(v) if v else None for L, v in hs.items()}), out / "generic.tmp")
        os.replace(out / "generic.tmp", generic)


# ---------------------------------------------------------------- stage B: one unit
def fit_das(run, train, rank, d, seed, epochs, bs, lr, dev):
    g = torch.Generator().manual_seed(seed)
    W = torch.nn.Parameter(torch.linalg.qr(torch.randn(d, rank, generator=g))[0].to(dev))   # orthonormal start
    opt = torch.optim.Adam([W], lr=lr)
    cands = sorted({p["a"] for p in train} | {p["b"] for p in train}); c = torch.tensor(cands, device=dev)
    import random
    rnd = random.Random(seed); cut = int(.8 * len(train)); tr, va = train[:cut], train[cut:]

    def bucket(lg):
        lp = lg.log_softmax(-1); q = lp[:, c]; rest = torch.log1p(-q.exp().sum(-1).clamp(max=1 - 1e-6)); return torch.cat([q, rest[:, None]], -1)

    hist = []
    for _ in range(epochs):
        rnd.shuffle(tr); tot = 0.0; n = 0
        for i in range(0, len(tr), bs):
            P = tr[i:i + bs]; U = torch.linalg.qr(W)[0]; dl = torch.cat([p["xa"] - p["xb"] for p in P]).to(dev)
            lg = run(P, place(P, (dl @ U) @ U.T, d, dev)); tgt = bucket(torch.stack([p["la"] for p in P]).float().to(dev))
            loss = (tgt.exp() * (tgt - bucket(lg))).sum(-1).mean()
            opt.zero_grad(); (loss * 512).backward(); opt.step()
            tot += loss.item(); n += 1
        hist.append(tot / n)
    U = torch.linalg.qr(W)[0].detach(); ok = 0
    with torch.no_grad():
        for i in range(0, len(va), bs):
            P = va[i:i + bs]; dl = torch.cat([p["xa"] - p["xb"] for p in P]).to(dev)
            ok += (run(P, place(P, (dl @ U) @ U.T, d, dev)).argmax(-1).cpu() == torch.tensor([p["a"] for p in P])).sum().item()
    return U, ok / max(1, len(va)), hist


def path_grad(run, P, delta, d, dev, t):
    v = (t * delta).detach().requires_grad_(True); lg = run(P, place(P, v, d, dev))
    a = torch.tensor([p["a"] for p in P], device=dev); b = torch.tensor([p["b"] for p in P], device=dev); j = torch.arange(len(P), device=dev)
    return torch.autograd.grad((lg[j, a] - lg[j, b]).sum() * 64, v)[0].float() / 64


def per_pair(x, lengths):
    """Sum a (tokens, ...) tensor over the tokens of each pair."""
    return torch.stack([c.sum(0) for c in x.split(lengths)])


def unit(a):
    cfg = PRESETS[a.preset]; L, task = a.layer, a.task
    final = Path(a.out) / "units" / f"{a.preset}__{task}__L{L}"
    if (final / "done").exists():
        return
    cache = Path(a.cache) / a.preset
    pairs = torch.load(cache / f"{task}.pt", weights_only=False)
    if pairs is None:
        final.mkdir(parents=True, exist_ok=True); (final / "done").write_text("skipped"); return
    for p in pairs:
        p["xa"], p["H"] = p["xa"][L], p["H"][L]; p["xb"] = p["H"][p["first"]:]
    gen = torch.load(cache / "generic.pt", weights_only=False)
    devs = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())] or [torch.device("cpu")]
    dev = devs[0]
    dtype = getattr(torch, cfg["dtype"]) if dev.type == "cuda" else torch.float32
    t0 = time.time(); lock = None
    if a.preset == "gemma9":                                               # 18 GB of RAM while loading: one at a time
        lock = open(Path(a.cache) / "load9.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX)
    m, tok = load_model(a.preset, dtype)
    d = m.config.hidden_size
    full = Model(m, tok, [torch.device("cpu")]) if a.verify else None
    ref = None
    if full:
        with torch.no_grad():
            ref = full.run([p["B"] for p in pairs[:2]])
        del full; m, tok = load_model(a.preset, dtype)
    R = Model(m, tok, devs, first=L + 1); run = Patcher(R, d)
    if lock:
        lock.close()                                                       # the next 9B unit may load now
    meta_time = dict(load=time.time() - t0)
    with torch.no_grad():                                                   # suffix run must reproduce the full model
        got = run(pairs[:8]).cpu(); want = torch.stack([p["lb"] for p in pairs[:8]]).float()
        ab = torch.tensor([[p["a"], p["b"]] for p in pairs[:8]])
        err = ((got.gather(1, ab) - want.gather(1, ab)).diff(dim=1)).abs()
        mid, top = err.median().item(), err.max().item()
        log(f"suffix check: logit-difference error median {mid:.4f}, largest {top:.4f}" + (f"; full-model {(got[:2] - ref.cpu()).abs().max().item():.4f}" if ref is not None else ""))
        if not (top < .02 if dtype == torch.float32 else mid < .5 and top < 1.5):        # 16-bit logits are 0.125 - 0.25 apart
            sys.exit("suffix model does not reproduce the full model; stop")
    specs = {n: resolve_sae(s, L) for n, s in cfg["sae"].items()}
    saes = [load_sae(n, s, L, d, dev) for n, s in specs.items()]
    train, test = [p for p in pairs if p["train"]], [p for p in pairs if not p["train"]]
    tag = cfg["model"].split("/")[-1].lower()
    cells, steps, rows, meta = [], [], [], dict(preset=a.preset, task=task, layer=L, saes=specs, dtype=str(dtype), device=str(dev), das=[])
    Us = []
    for sd in range(a.seeds):
        t1 = time.time()
        U, val, hist = fit_das(run, list(train), a.rank, d, 1000 * L + sd, a.epochs, a.das_bs, a.lr, dev)
        meta_time["das_step"] = (time.time() - t1) / (a.epochs * int(np.ceil(int(.8 * len(train)) / a.das_bs)))
        Us.append(U.cpu()); meta["das"].append(dict(seed=sd, val=val, loss=hist))
        log(f"  seed {sd}: subspace loss {hist[0]:.3f} -> {hist[-1]:.3f}, held-out accuracy {val:.2f}")
        t1 = time.time()
        rows += evaluate(a, run, test, train, U, saes, d, dev, sd)
        meta_time["eval_batch"] = (time.time() - t1) / int(np.ceil(len(test) / a.grad_bs))
        if sd == 0:
            t1 = time.time(); rows += generic_rows(a, R, gen, saes, dev, L); meta_time["generic"] = time.time() - t1
    t1 = time.time()                                                        # a subspace that is not trained on the output
    diffs = torch.cat([p["xa"] - p["xb"] for p in train]).to(dev).float()
    V = torch.linalg.eigh(diffs.T @ diffs)[1][:, -a.rank:].contiguous(); del diffs
    rows += evaluate(a, run, test, train, V, saes, d, dev, 0, pca=True)
    meta_time["pca"] = time.time() - t1; Us.append(V.cpu())
    tmp = scratch_dir(final); torch.save(dict(U=Us, meta=meta), tmp / "U.pt")          # U: the DAS seeds, then PCA
    df = pd.DataFrame(rows); df.to_csv(tmp / "pairs.csv.gz", index=False)
    summarise(df, task, L, tag, saes, test, meta, cells, steps)
    pd.DataFrame(cells).to_csv(tmp / "cells.csv", index=False); pd.DataFrame(steps).to_csv(tmp / "steps.csv", index=False)
    meta["seconds"] = time.time() - t0; meta["time"] = meta_time
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1)); (tmp / "done").write_text("ok")
    shutil.rmtree(final, ignore_errors=True); os.replace(tmp, final)
    log(f"unit done in {time.time() - t0:.0f} s")


def evaluate(a, run, test, train, U, saes, d, dev, seed, pca=False):
    """One row per (dictionary, route, p, pair). Everything a predictor needs is stored per pair."""
    pr = lambda x: (x @ U) @ U.T; rows = []
    with torch.no_grad():                                                   # gradient-free latent sets from TRAIN pairs
        score_lat = [0.0] * len(saes)
        for i in range(0, len(train), a.bs):
            P = train[i:i + a.bs]; xa = torch.cat([p["xa"] for p in P]).to(dev); xb = torch.cat([p["xb"] for p in P]).to(dev)
            for k, s in enumerate(saes):
                score_lat[k] = score_lat[k] + (s.encode(xa) - s.encode(xb)).abs().sum(0) * s.Wd.norm(dim=1)
        fixed = [sc.argsort(descending=True) for sc in score_lat]
    mean_b = torch.cat([p["xb"] for p in test]).mean(0).to(dev)                 # centre for FVU on task tokens

    for i0 in range(0, len(test), a.grad_bs):
        P = test[i0:i0 + a.grad_bs]; lens = [len(p["xb"]) for p in P]; pid = list(range(i0, i0 + len(P)))
        xb = torch.cat([p["xb"] for p in P]).to(dev); dl = torch.cat([p["xa"] for p in P]).to(dev) - xb; ud = pr(dl)
        base, _ = score(torch.stack([p["lb"] for p in P]).float().to(dev), P, dev)
        G = {"U": {}, "full": {}}
        for t in PATH_T:
            G["U"][t] = path_grad(run, P, ud, d, dev, t)
            if not pca:
                G["full"][t] = path_grad(run, P, dl, d, dev, t)
        Gm = None if pca else sum(G["full"][t] for t in PATH_T[1:]) / 5
        lb = torch.stack([p["lb"] for p in P]).float().to(dev)
        base_prob = lb.softmax(-1)[torch.arange(len(P), device=dev), torch.tensor([p["a"] for p in P], device=dev)]

        def emit(dic, route, p, delta, target, G_, extra=None):
            with torch.no_grad():
                lg = run(P, place(P, delta, d, dev)); D, fl = score(lg, P, dev)
                prob = lg.softmax(-1)[torch.arange(len(P), device=dev), torch.tensor([p["a"] for p in P], device=dev)]
            if pca:
                route = {"U_direct": "P_direct", "U": "P"}[route]
            cols = dict(eff=[x - y for x, y in zip(D, base)], flip=[int(v) for v in fl], dprob=(prob - base_prob).tolist(),
                        rq=per_pair((delta * target).sum(-1), lens).tolist(), rr=per_pair((delta ** 2).sum(-1), lens).tolist(),
                        qq=per_pair((target ** 2).sum(-1), lens).tolist())
            for t in PATH_T:
                cols[f"n{t}"] = per_pair((G_[t] * delta).sum(-1), lens).tolist(); cols[f"d{t}"] = per_pair((G_[t] * target).sum(-1), lens).tolist()
            cols |= extra or {}
            rows.extend(dict(seed=seed, dictionary=dic, route=route, p=p, pair=pid[j], **{k: v[j] for k, v in cols.items()}) for j in range(len(P)))

        for p in STEPS:
            emit("-", "U_direct", p, p * ud, p * ud, G["U"])
            if not pca:
                emit("-", "full_direct", p, p * dl, p * dl, G["full"])
        for k, s in enumerate(saes):
            with torch.no_grad():
                fb = s.encode(xb); rb = s.decode(fb); fa = s.encode(xb + dl); df = fa - fb
                recon = dict(err=per_pair(((xb - rb) ** 2).sum(-1), lens).tolist(), l0=per_pair((fb > 0).sum(-1).float(), lens).tolist(),
                             ntok=lens, var=per_pair(((xb - mean_b) ** 2).sum(-1), lens).tolist())
            if not pca:
                emit(s.name, "full", 1.0, s.decode(fa) - rb, dl, G["full"], recon)
            for p in STEPS:
                with torch.no_grad():
                    f = s.encode(xb + p * dl); r = pr((f - fb) @ s.Wd)
                    new = per_pair((pr((f * ((f > 0) & (fb <= 0))) @ s.Wd) * (p * ud)).sum(-1), lens).tolist()
                emit(s.name, "U", p, r, p * ud, G["U"], dict(new=new))
            if pca:
                continue
            with torch.no_grad():                                           # latent edits: attribution = <G, df_j W_dec_j>
                attr = df * (Gm @ s.Wd.T)
                order = torch.cat([per_pair(c, [len(c)]) for c in attr.split(lens)]).argsort(1, descending=True)
            for n in KS:
                for name, chosen in ((f"top{n}", [order[j, :n] for j in range(len(P))]), (f"fix{n}", [fixed[k][:n]] * len(P))):
                    with torch.no_grad():
                        delta = torch.cat([c[:, idx] @ s.Wd[idx] for c, idx in zip(df.split(lens), chosen)])
                    emit(s.name, name, 1.0, delta, dl, G["full"])

    return rows


def generic_rows(a, R, gen, saes, dev, L):
    H = gen["H"].get(L)
    if H is None:
        return []
    ids = gen["ids"]; acc = {s.name: np.zeros(5) for s in saes}          # err, sum x^2, |sum x|^2 parts, ce, ce_base
    total = torch.zeros(H.shape[-1], dtype=torch.float64); ntok = 0
    head = R.m.lm_head

    def ce(h, rows):
        t, mask, _ = R.batch(rows); R.h = h
        out = R.base(inputs_embeds=h.to(head.weight.dtype), attention_mask=mask, use_cache=False).last_hidden_state
        lg = head(out[:, :-1].to(R.end)).float()
        cap = getattr(R.m.config, "final_logit_softcapping", None)
        if cap:
            lg = cap * torch.tanh(lg / cap)
        return -lg.log_softmax(-1).gather(2, t[:, 1:, None].to(lg.device)).mean().item()

    with torch.no_grad():
        for i in range(len(ids)):
            h = H[i:i + 1].to(dev); rows = ids[i:i + 1]; base = ce(h, rows)
            x = h[:, 1:].reshape(-1, h.shape[-1]); total += x.sum(0).double().cpu(); ntok += len(x)
            for s in saes:
                xh = s(x); xh_h = h.clone(); xh_h[:, 1:] = xh.reshape(h[:, 1:].shape)   # the first token is kept and not counted
                acc[s.name] += [((x - xh) ** 2).sum().item(), (x ** 2).sum().item(), 0, ce(xh_h, rows) * len(rows), base * len(rows)]
    rows = []
    for s in saes:
        err, sq, _, c, b = acc[s.name]; var = sq - (total ** 2).sum().item() / ntok
        rows.append(dict(seed=0, dictionary=s.name, route="generic", p=1.0, pair=-1, fvu_generic=err / var, ce_delta=(c - b) / len(ids)))
    return rows


def summarise(df, task, L, tag, saes, test, meta, cells, steps):
    """Means over seeds and pairs, in the column names of the earlier sweep."""
    ev = df[df.route != "generic"]
    m = ev.groupby(["dictionary", "route", "p"]).sum(numeric_only=True)
    n = ev.groupby(["dictionary", "route", "p"]).size()
    G = lambda row, k: sum(row[f"{k}{t}"] for t in PATH_T[1:])
    eff = lambda d, r, p: m.loc[(d, r, p), "eff"] / n.loc[(d, r, p)]
    clean = float(np.mean([p["clean"][0] - p["clean"][1] for p in test]))
    for s in saes:
        nm = f"L{L}_{tag}_{s.name}"; full = m.loc[(s.name, "full", 1.0)]
        g = df[(df.route == "generic") & (df.dictionary == s.name)]
        r = dict(exp="GB", task=task, layer=L, dictionary=nm, preset=meta["preset"], sae_file=meta["saes"][s.name], addon="none", family="das8v2_kl",
                 role="canonical", n_pairs=len(test), n_seeds=len(meta["das"]), das_val=np.mean([x["val"] for x in meta["das"]]),
                 effect_full=eff("-", "full_direct", 1.0), effect_clean=clean, fvu_task=full["err"] / full["var"], l0_task=full["l0"] / full["ntok"],
                 fvu_diff=(full["rr"] - 2 * full["rq"] + full["qq"]) / full["qq"], cap_full=eff(s.name, "full", 1.0) / eff("-", "full_direct", 1.0),
                 fvu_generic=g.fvu_generic.iloc[0] if len(g) else np.nan, ce_delta_generic=g.ce_delta.iloc[0] if len(g) else np.nan)
        for route in [f"{a}{k}" for a in ("top", "fix") for k in KS]:
            r[f"cap_{route}"] = eff(s.name, route, 1.0) / eff("-", "full_direct", 1.0)
        for p in STEPS:
            k = f"{round(100 * p)}"; x = m.loc[(s.name, "U", p)]; ed, es = eff("-", "U_direct", p), eff(s.name, "U", p)
            r |= {f"cap_{k}": es / ed, f"effect_U_{k}": ed, f"flip_true_{k}": m.loc[("-", "U_direct", p), "flip"] / n.loc[("-", "U_direct", p)],
                  f"flip_feat_{k}": x["flip"] / n.loc[(s.name, "U", p)]}
            gam = dict(gain=x["rq"] / x["qq"], gain_effect_weighted=G(x, "n") / G(x, "d"), gain_start=x["n0.02"] / x["d0.02"],
                       fvu_U=(x["rr"] - 2 * x["rq"] + x["qq"]) / x["qq"])
            steps.append(dict(task=task, layer=L, dictionary=nm, p=p, direct=ed, sae=es, capture=es / ed, new_latent_share=x["new"] / x["rq"], **gam))
            if p == 1.0:
                r |= gam
        r["share_U"] = r["effect_U_100"] / r["effect_full"]
        prob = lambda d_, route: m.loc[(d_, route, 1.0), "dprob"] / n.loc[(d_, route, 1.0)]
        r["cap_prob"] = prob(s.name, "U") / prob("-", "U_direct")
        x = m.loc[(s.name, "P", 1.0)]; ed = eff("-", "P_direct", 1.0)
        r |= dict(pca_cap=eff(s.name, "P", 1.0) / ed, pca_share=ed / r["effect_full"], pca_gain=x["rq"] / x["qq"], pca_gain_w=G(x, "n") / G(x, "d"),
                  pca_fvu_U=(x["rr"] - 2 * x["rq"] + x["qq"]) / x["qq"])
        cells.append(r)
        log(f"  {nm} {task}: DAS val {r['das_val']:.2f} share_U {r['share_U']:.2f} | capture {r['cap_100']:.2f} gain_w {r['gain_effect_weighted']:.2f} "
            f"FVU {r['fvu_task']:.2f} diff {r['fvu_diff']:.2f} inU {r['fvu_U']:.2f}")


# ---------------------------------------------------------------- scheduler
def smoke_tasks(cfg):
    return ["entity_track"] if "entity_track" in cfg["tasks"] else cfg["tasks"][:1]


def units(a):
    out = []
    for pre in a.presets:
        cfg = PRESETS[pre]
        for L in (cfg["layers"][:1] if a.smoke else cfg["layers"]):
            for task in (smoke_tasks(cfg) if a.smoke else cfg["tasks"]):
                out.append(dict(preset=pre, layer=L, task=task, gpus=gpus_needed(pre, L)))
    if a.only:
        out = [u for u in out if f"{u['preset']}:{u['task']}:{u['layer']}" in a.only]
    return sorted(out, key=lambda u: (-u["gpus"], -(u["preset"] == "gemma9"), -u["preset"].startswith("suite"), u["layer"]))


def child(a, what, extra, gpu_ids, name, threads):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(gpu_ids), OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    cmd = [sys.executable, __file__, what, "--out", a.out, "--cache", a.cache, *extra] + (["--smoke"] if a.smoke else [])
    lf = open(Path(a.out) / "logs" / f"{name}.log", "a")
    return subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)


def done(a, u):
    return (Path(a.out) / "units" / f"{u['preset']}__{u['task']}__L{u['layer']}" / "done").exists()


def run_all(a):
    out = Path(a.out); (out / "logs").mkdir(parents=True, exist_ok=True)
    gpus = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g] or [str(i) for i in range(torch.cuda.device_count())]
    cores = len(os.sched_getaffinity(0)); cpu_threads = max(cores - 2 * max(1, len(gpus)), 0)
    todo = [u for u in units(a) if not done(a, u)]
    log(f"{len(todo)} units to do; GPUs {gpus}; {cores} cores, {cpu_threads} for the CPU worker")
    for pre in a.presets:                                                   # stage A is short and uses every GPU
        if any(u["preset"] == pre for u in todo):
            t0 = time.time()
            if child(a, "prepare", ["--preset", pre], gpus, f"prepare_{pre}", max(cores // 2, 1)).wait():
                log(f"PREPARE FAILED for {pre} (see logs/prepare_{pre}.log); its units are skipped")
                todo = [u for u in todo if u["preset"] != pre]
            else:
                log(f"prepared {pre} in {time.time() - t0:.0f} s")
    free = list(gpus) or ["0"]; running, fails = [], {}
    cpu_ok = not a.no_cpu and cpu_threads >= 8 and gpus
    total = len(todo); finished = 0; start = time.time()

    def launch(u, ids, slot):
        name = f"{u['preset']}__{u['task']}__L{u['layer']}" + ("__cpu" if slot == "cpu" else "")
        extra = ["--preset", u["preset"], "--task", u["task"], "--layer", str(u["layer"])]
        if fails.get((u["preset"], u["task"], u["layer"])):                 # second attempt: smaller batches (GPU memory)
            extra += ["--grad-bs", str(max(PRESETS[u["preset"]].get("grad_bs", 4) // 2, 1)), "--bs", "8"]
        log(f"start {name} on {'CPU' if slot == 'cpu' else 'GPU ' + ','.join(ids)}")
        running.append(dict(u=u, ids=ids, slot=slot, t0=time.time(),
                            proc=child(a, "unit", extra, [] if slot == "cpu" else ids, name, cpu_threads if slot == "cpu" else 2)))

    while todo or running:
        for u in list(todo):
            need = min(u["gpus"], len(gpus) or 1)
            if len(free) >= need:
                ids, free = free[:need], free[need:]; todo.remove(u); launch(u, ids, "gpu")
            elif u["gpus"] > 1:
                break                                                       # hold the free card for the two-card unit
        if cpu_ok and not any(r["slot"] == "cpu" for r in running):        # CPU: only Gemma 3 (float32 everywhere) and only early
            pool = [u for u in todo if u["preset"].endswith("gemma3")]
            if pool and len(todo) > 8:
                u = pool[-1]; todo.remove(u); launch(u, [], "cpu")
        if free and not todo:                                               # a GPU is idle: take over the CPU's unit
            for r in [r for r in running if r["slot"] == "cpu"]:
                if not any(x is not r and x["u"] == r["u"] for x in running):
                    launch(r["u"], [free.pop(0)], "gpu")
        time.sleep(a.poll)
        for r in list(running):
            if r not in running:
                continue
            code = r["proc"].poll()
            if code is None:
                continue
            running.remove(r)
            if r["slot"] == "gpu":
                free += r["ids"]
            key = (r["u"]["preset"], r["u"]["task"], r["u"]["layer"])
            if done(a, r["u"]):
                for x in [x for x in running if x["u"] == r["u"]]:
                    x["proc"].kill(); x["proc"].wait(); running.remove(x)
                    free += x["ids"] if x["slot"] == "gpu" else []
                finished += 1
                left = (time.time() - start) / finished * (total - finished) / 60
                log(f"done {key} in {(time.time() - r['t0']) / 60:.1f} min ({finished}/{total}; about {left:.0f} min left)")
            elif r["slot"] == "cpu":
                cpu_ok = False; log(f"CPU unit {key} failed (exit {code}); CPU worker off"); todo.insert(0, r["u"])
            else:
                fails[key] = fails.get(key, 0) + 1
                log(f"FAILED {key} exit {code} (attempt {fails[key]}); see logs/")
                if fails[key] < 2:
                    todo.append(r["u"])
    bad = [u for u in units(a) if not done(a, u)]
    log(f"finished: {len(units(a)) - len(bad)} of {len(units(a))} units" + (f"; missing {bad}" if bad else ""))
    merge(a)
    return 1 if bad else 0


def merge(a):
    for f in ("cells.csv", "steps.csv"):
        parts = []
        for p in sorted((Path(a.out) / "units").glob(f"*/{f}")):
            if p.parent.name.endswith(".tmp"):
                continue
            x = pd.read_csv(p); x.insert(0, "preset_", p.parent.name.split("__")[0]); parts.append(x)
        if parts:
            pd.concat(parts).to_csv(Path(a.out) / f, index=False)


# reference: results_all/gemma3_res/cells.csv. Tolerances fixed before the first run.
FIXED_TOL = dict(effect_clean=("rel", .01), effect_full=("rel", .01), cap_full=("abs", .01))       # no subspace involved
DAS_TOL = dict(share_U=("abs", .08), das_val=("abs", .10), cap_100=("abs", .03), gain_effect_weighted=("abs", .03))


def compare(new, old):
    """One line per unit, SAE and quantity: (ok, kind, text)."""
    out = []
    for _, r in new.iterrows():
        sae = r.dictionary.split("_", 2)[2]
        o = old[(old.task == r.task) & (old.layer == r.layer) & (old.dictionary.str.split("_", n=2).str[2] == sae)]
        if len(o) != 1:
            out.append((False, "fixed", f"no reference for {r.task} L{r.layer} {sae}")); continue
        for kind, tols in (("fixed", FIXED_TOL), ("das", DAS_TOL)):
            for k, (mode, tol) in tols.items():
                x, y = float(r[k]), float(o[k].iloc[0]); diff = abs(x - y) / (abs(y) if mode == "rel" else 1)
                out.append((diff <= tol, kind, f"{r.task} L{r.layer} {sae:6s} {k:22s} new {x:9.4f} old {y:9.4f}"))
    return out


def gate(a):
    """Two full-size Gemma 3 units compared with the earlier sweep. They are reused by the full run."""
    a.presets, a.only, a.no_cpu = ["gemma3"], ["gemma3:people_cities:15", "gemma3:ioi_control:15"], True
    if run_all(a):
        return 1
    new = pd.concat([pd.read_csv(Path(a.out) / "units" / f"gemma3__{t}__L15" / "cells.csv") for t in ("people_cities", "ioi_control")])
    res = compare(new, pd.read_csv(Path(a.old) / "gemma3_res" / "cells.csv"))
    for ok, kind, text in res:
        print("PASS" if ok else "FAIL", kind, text)
    if not all(ok for ok, kind, _ in res if kind == "fixed"):
        log("GATE FAILED on quantities that do not depend on the subspace: stop and send logs/"); return 1
    if not all(ok for ok, _, _ in res):
        log("GATE: pairs and model match, the subspaces differ. The batch is usable as new fits; never mix its rows with old ones."); return 2
    log("GATE PASSED"); return 0


def project(a):
    """Wall-clock estimate from the smoke run's timings: full-size steps and batches per unit."""
    total = 0.0
    for pre in a.presets:
        cfg = PRESETS[pre]; metas = [json.loads(p.read_text()) for p in (Path(a.out) / "units").glob(f"{pre}__*/meta.json") if not p.parent.name.endswith(".tmp")]
        if not metas:
            log(f"  {pre}: no smoke unit finished, no estimate"); continue
        t = metas[0]["time"]; gb_ = cfg.get("grad_bs", 4)
        unit_s = t["load"] + 3 * (10 * 60 * t["das_step"] + int(np.ceil(150 / gb_)) * t["eval_batch"]) + 8 * t.get("generic", 0) + t.get("pca", 0) * 150 / 12
        for L in cfg["layers"]:
            total += unit_s * gpus_needed(pre, L) * len(cfg["tasks"])
        log(f"  {pre}: about {unit_s / 60:.0f} min per unit at layer {metas[0]['layer']} (DAS step {t['das_step']:.2f} s, eval batch {t['eval_batch']:.0f} s)")
    log(f"PROJECTED {total / 3600:.0f} GPU-hours, about {total / 3600 / 4:.0f} h on four GPUs (rough; smoke batches are small)")
    return 0


def check(a):
    from huggingface_hub import HfApi, hf_hub_download
    ok = True
    log(f"GPUs {torch.cuda.device_count()}, cores {len(os.sched_getaffinity(0))}, free disk at {a.out}: "
        f"{shutil.disk_usage(Path(a.out).parent if not Path(a.out).exists() else a.out).free / 1e9:.0f} GB (need about 80)")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        import harness.dict_formats, harness.natural  # noqa: E401, F401
    except Exception as e:  # noqa: BLE001
        ok = False; log(f"  FAIL harness import: {type(e).__name__}: {e}")
    for pre in a.presets:
        cfg = PRESETS[pre]
        try:
            hf_hub_download(cfg["model"], "config.json")
            files = {L: {n: resolve_sae(s, L) for n, s in cfg["sae"].items()} for L in cfg["layers"]}
            for L, v in files.items():
                for spec in v.values():
                    if spec.startswith("registry:"):
                        e = registry_entry(spec.split(":", 1)[1])
                        if not all(HfApi().file_exists(e["repo"], f, revision=e["revision"]) for f in e["files"]):
                            raise FileNotFoundError(spec)
                        continue
                    repo, fn = spec.split("::"); fn = re.sub(r":\d+$", "", fn).replace("{L}", str(L))
                    if not HfApi().file_exists(repo, fn):
                        raise FileNotFoundError(f"{repo}/{fn}")
            log(f"  ok {pre}: {cfg['model']}; SAEs at layer {cfg['layers'][0]}: {list(files[cfg['layers'][0]].values())}")
        except Exception as e:  # noqa: BLE001
            ok = False; log(f"  FAIL {pre}: {type(e).__name__}: {str(e)[:200]}")
    try:
        from datasets import load_dataset
        log(f"  ok generic text: {len(load_dataset('NeelNanda/pile-10k', split='train'))} passages")
    except Exception as e:  # noqa: BLE001
        ok = False; log(f"  FAIL generic text: {type(e).__name__}: {str(e)[:200]}")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["run", "prepare", "unit", "check", "merge", "gate", "project"])
    ap.add_argument("--only", nargs="+", help="units as preset:task:layer"); ap.add_argument("--old", default="results_all")
    ap.add_argument("--out", default="gain_batch_out"); ap.add_argument("--cache", help="cached hidden states (big; default OUT/cache)"); ap.add_argument("--presets", nargs="+", default=MAIN)
    ap.add_argument("--preset"); ap.add_argument("--task"); ap.add_argument("--layer", type=int)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--no-cpu", action="store_true"); ap.add_argument("--verify", action="store_true")
    ap.add_argument("--n-train", type=int); ap.add_argument("--n-test", type=int); ap.add_argument("--epochs", type=int); ap.add_argument("--seeds", type=int)
    ap.add_argument("--rank", type=int, default=8); ap.add_argument("--lr", type=float, default=1e-2); ap.add_argument("--poll", type=float, default=10)
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--das-bs", type=int, default=4); ap.add_argument("--grad-bs", type=int)
    a = ap.parse_args(argv)
    for k, full, small in (("n_train", 300, 40), ("n_test", 150, 12), ("epochs", 10, 1), ("seeds", 3, 1)):
        if getattr(a, k) is None:
            setattr(a, k, small if a.smoke else full)
    a.out = str(Path(a.out).resolve())
    if a.smoke and not a.out.endswith("_smoke"):
        a.out += "_smoke"                                                   # never mix smoke caches with real ones
    a.cache = str(Path(a.cache).resolve()) if a.cache else str(Path(a.out) / "cache")
    if a.smoke and a.cache != str(Path(a.out) / "cache") and not a.cache.endswith("_smoke"):
        a.cache += "_smoke"
    if a.what in ("prepare", "unit"):
        cfg = PRESETS[a.preset]
        if a.preset == "gemma9":
            a.bs = min(a.bs, 8)
        if a.grad_bs is None:
            a.grad_bs = 4 if a.smoke and a.preset == "gemma9" else cfg.get("grad_bs", 4)
        a.tasks = smoke_tasks(cfg) if a.smoke else cfg["tasks"]; a.layers = cfg["layers"][:1] if a.smoke else cfg["layers"]
        return prepare(a) if a.what == "prepare" else unit(a)
    return {"run": run_all, "check": check, "merge": merge, "gate": gate, "project": project}[a.what](a)


if __name__ == "__main__":
    sys.exit(main() or 0)
