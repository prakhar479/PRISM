#!/usr/bin/env python3
"""Capture, gain and dose-response for any causal LM with public residual-stream SAEs. One run covers:
  E1  the gain itself at 13 step sizes, and the share of the difference carried by newly active latents
  E2  an effect-weighted gain (tokens weighted by the answer gradient; no hand-picked positions)
  E3  the full difference patched without a subspace
  E4  a second model family (Qwen3-1.7B-Base with Qwen-Scope TopK SAEs by default)
and two new tasks that test the prediction in Section 6.4 (see PREDICTION below).

    pip install torch transformers safetensors huggingface_hub pandas
    CUDA_VISIBLE_DEVICES=0 python gain_sweep.py --layers 4 8 12   --out qwen_a
    CUDA_VISIBLE_DEVICES=1 python gain_sweep.py --layers 16 20 24 --out qwen_b

Output: OUT/cells.csv (same columns as results_all/cells.csv, so scripts/analysis helpers read it), OUT/steps.csv
(one row per setting and step), OUT/log.txt. Finished (task, layer) pairs are skipped on restart.

SAE argument: NAME=REPO_OR_DIR::PATTERN, with {L} for the layer. TopK SAEs need :K at the end. Examples
  k50=Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50::layer{L}.sae.pt:50
  16k=google/gemma-scope-2b-pt-res::layer_{L}/width_16k/average_l0_82/params.npz      (JumpReLU: no K)
Gemma 3 overflows in half precision: use --dtype float32 there.

PREDICTION, fixed before any run of this script: the SAE's own part of the step-size rise is positive on the
open-vocabulary tasks (people_cities, people_foods) and not on the closed-vocabulary ones (entity_track, switch_state),
and on the open-vocabulary tasks it is larger for the sparser SAE.
"""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

STEPS = [.05, .1, .15, .2, .25, .35, .5, .6, .75, 1.0, 1.25, 1.5, 2.0]
NAMES = "Nina Anil Paul James Mary John Anna Peter Laura David Emma Mark Sara Tom Lisa Kevin Alice Brian Diana Eric".split()
CITIES = "London Mumbai Prague Paris Berlin Madrid Rome Tokyo Cairo Oslo Dublin Vienna Athens Lisbon Moscow Boston Chicago Sydney Toronto Seattle".split()
FOODS = "pasta rice bread soup pizza salad cheese fish chicken cake fruit corn beans eggs honey sushi curry steak bacon toast".split()
OBJECTS = "bell lamp book cup key ball coin ring shoe hat pen box clock spoon plate bag rope drum doll flag".split()
BOXES = "B C D F G H J K L M N P R S T V".split()
PLACES = "school park store office beach library station market hospital garden".split()
GIFTS = "gift book drink ring letter ball snack flower hat key".split()


# ---------------------------------------------------------------- prompts
def recall(rng, values, stem):
    """X's home is in C, with distractors; the queried value differs between A and B."""
    lines = []
    for _ in range(5):
        a, b = rng.sample(NAMES, 2); u, v = rng.sample(values, 2); q, w = rng.choice([(a, u), (b, v)])
        lines.append(f"{stem.format(a)} {u}. {stem.format(b)} {v}. {stem.format(q)} {w}.")
    a, b = rng.sample(NAMES, 2); d, x, y = rng.sample(values, 3)
    if rng.random() < .5:
        t = lambda z: f"{stem.format(a)} {d}. {stem.format(b)} {z}. {stem.format(b)}"
    else:
        t = lambda z: f"{stem.format(b)} {z}. {stem.format(a)} {d}. {stem.format(b)}"
    return "\n".join(lines + [t(x)]), "\n".join(lines + [t(y)]), " " + x, " " + y


def tracking(rng):
    lines = []
    for _ in range(5):
        o, p = rng.sample(OBJECTS, 2); u, v = rng.sample(BOXES, 2); q, w = rng.choice([(o, u), (p, v)])
        lines.append(f"The {o} goes to box {u}. The {p} goes to box {v}. The {q} is in box {w}.")
    o, p = rng.sample(OBJECTS, 2); d, x, y = rng.sample(BOXES, 3)
    t = lambda z: f"The {o} goes to box {d}. The {p} goes to box {z}. The {p} is in box"
    return "\n".join(lines + [t(x)]), "\n".join(lines + [t(y)]), " " + x, " " + y


def switch(rng):
    lines = []
    for _ in range(5):
        o, p = rng.sample(OBJECTS, 2); u, v = rng.choice(["on", "off"]), rng.choice(["on", "off"]); q, w = rng.choice([(o, u), (p, v)])
        lines.append(f"The {o} is turned {u}. The {p} is turned {v}. So the {q} is {w}.")
    o, p = rng.sample(OBJECTS, 2); d = rng.choice(["on", "off"]); x, y = rng.sample(["on", "off"], 2)
    t = lambda z: f"The {o} is turned {d}. The {p} is turned {z}. So the {p} is"
    return "\n".join(lines + [t(x)]), "\n".join(lines + [t(y)]), " " + x, " " + y


def ioi(rng):
    def line(a, b, s, end=True):
        r = b if s == a else a
        return f"When {a} and {b} went to the {rng_place}, {s} gave a {rng_gift} to" + (f" {r}." if end else "")
    lines = []
    for _ in range(3):
        rng_place, rng_gift = rng.choice(PLACES), rng.choice(GIFTS); a, b = rng.sample(NAMES, 2); lines.append(line(a, b, rng.choice([a, b])))
    rng_place, rng_gift = rng.choice(PLACES), rng.choice(GIFTS); a, b = rng.sample(NAMES, 2)
    return "\n".join(lines + [line(a, b, b, False)]), "\n".join(lines + [line(a, b, a, False)]), " " + a, " " + b


TASKS = {
    "people_cities": lambda r: recall(r, CITIES, "{}'s home is in"),
    "people_foods": lambda r: recall(r, FOODS, "{}'s favorite food is"),
    "entity_track": tracking,
    "switch_state": switch,
    "ioi_control": ioi,
}


# ---------------------------------------------------------------- SAE
class SAE:
    def __init__(self, spec, layer, d_model, device):
        self.name, rest = spec.split("=", 1)
        where, pattern = rest.split("::")
        self.k = None
        if ":" in pattern:
            pattern, k = pattern.rsplit(":", 1); self.k = int(k)
        fn = pattern.replace("{L}", str(layer)); path = Path(where) / fn
        if not path.exists():
            from huggingface_hub import hf_hub_download
            path = Path(hf_hub_download(where, fn))
        if path.suffix == ".npz":
            t = {k: torch.from_numpy(v) for k, v in np.load(path).items()}
        elif path.suffix == ".safetensors":
            from safetensors.torch import load_file
            t = load_file(str(path))
        else:
            t = torch.load(path, map_location="cpu", weights_only=True)
        t = {k.lower(): v.float().to(device) for k, v in t.items() if torch.is_tensor(v)}
        self.We = t["w_enc"] if t["w_enc"].shape[0] == d_model else t["w_enc"].T      # (d_model, d_sae)
        self.Wd = t["w_dec"] if t["w_dec"].shape[1] == d_model else t["w_dec"].T      # (d_sae, d_model)
        self.be, self.bd, self.th = t["b_enc"], t["b_dec"], t.get("threshold")
        if self.th is None and self.k is None:
            sys.exit(f"{self.name}: no threshold in the file, so give K at the end of the pattern (…:50)")

    def encode(self, x):
        z = x @ self.We + self.be
        if self.k:
            v, i = z.topk(self.k, -1)
            return torch.zeros_like(z).scatter_(-1, i, v)
        return z * (z > self.th)

    def decode(self, f):
        return f @ self.Wd + self.bd

    def __call__(self, x):
        return self.decode(self.encode(x))


# ---------------------------------------------------------------- model runs
class Runner:
    def __init__(self, model, tok, device):
        self.m, self.tok, self.dev = model, tok, device
        base = model.model if hasattr(model, "model") else model
        self.layers = base.layers if hasattr(base, "layers") else base.language_model.layers
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    def batch(self, ids):
        n = max(map(len, ids)); t = torch.full((len(ids), n), self.pad); m = torch.zeros_like(t)
        for i, s in enumerate(ids):
            t[i, :len(s)] = torch.tensor(s); m[i, :len(s)] = 1
        return t.to(self.dev), m.to(self.dev), torch.tensor([len(s) - 1 for s in ids], device=self.dev)

    def run(self, ids, layer=None, add=None, grab=False):
        """Last-token logits (float32). add: (batch, positions, d) added to the output of `layer`. grab: also return that output."""
        t, m, last = self.batch(ids); got = {}

        def hook(_, __, out):
            h = out[0] if isinstance(out, tuple) else out
            if grab:
                got["x"] = h.detach().float()
            if add is None:
                return None
            h = (h.float() + add).to(h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

        hd = self.layers[layer].register_forward_hook(hook) if layer is not None else None
        try:
            base = self.m.model(input_ids=t, attention_mask=m, use_cache=False).last_hidden_state
        finally:
            if hd:
                hd.remove()
        lg = self.m.lm_head(base[torch.arange(len(ids), device=self.dev), last]).float()
        return (lg, got["x"]) if grab else lg


def make_pairs(R, task, n, seed, bs, allow_wrong=False):
    """Pairs of equal length, one differing token, single-token answers, both answered correctly."""
    rng, out, seen, tried = random.Random(seed), [], set(), 0
    enc = lambda s: R.tok(s)["input_ids"]
    while len(out) < n and tried < 40 * n + 400:
        cand = []
        while len(cand) < bs:
            a, b, x, y = TASKS[task](rng); tried += 1
            ia, ib = enc(a), enc(b); xa, yb = R.tok(x, add_special_tokens=False)["input_ids"], R.tok(y, add_special_tokens=False)["input_ids"]
            if len(ia) != len(ib) or len(xa) != 1 or len(yb) != 1 or (a, b) in seen:
                if tried > 40 * n + 400: break
                continue
            diff = [i for i, (u, v) in enumerate(zip(ia, ib)) if u != v]
            if not diff: continue
            seen.add((a, b)); cand.append(dict(A=ia, B=ib, a=xa[0], b=yb[0], first=diff[0]))
        if not cand: break
        with torch.no_grad():
            ta = R.run([c["A"] for c in cand]).argmax(-1).tolist(); tb = R.run([c["B"] for c in cand]).argmax(-1).tolist()
        out += [c for c, u, v in zip(cand, ta, tb) if allow_wrong or (u == c["a"] and v == c["b"])]
    return out[:n], tried


def cache(R, pairs, layer, bs):
    """Residuals from the first differing token on, plus clean logits, on the CPU."""
    for i in range(0, len(pairs), bs):
        P = pairs[i:i + bs]
        with torch.no_grad():
            la, xa = R.run([p["A"] for p in P], layer, grab=True); lb, xb = R.run([p["B"] for p in P], layer, grab=True)
        for j, p in enumerate(P):
            s = slice(p["first"], len(p["A"])); p["xa"], p["xb"] = xa[j, s].cpu(), xb[j, s].cpu()
            p["la"], p["lb"] = la[j].cpu(), lb[j].cpu()


def place(P, deltas, d, dev):
    n = max(len(p["B"]) for p in P); out = torch.zeros(len(P), n, d, device=dev)
    rows = [out[j, p["first"]:len(p["B"])] for j, p in enumerate(P)]
    if deltas.requires_grad:
        idx = torch.cat([torch.arange(p["first"], len(p["B"])) + j * n for j, p in enumerate(P)]).to(dev)
        return out.reshape(-1, d).index_put((idx,), deltas).reshape(len(P), n, d)
    k = 0
    for r in rows:
        r.copy_(deltas[k:k + len(r)]); k += len(r)
    return out


def fit_das(R, train, layer, rank, d, seed, epochs, bs, lr):
    g = torch.Generator().manual_seed(seed); W = torch.nn.Parameter(torch.randn(d, rank, generator=g).to(R.dev)); opt = torch.optim.Adam([W], lr=lr)
    cands = sorted({p["a"] for p in train} | {p["b"] for p in train}); c = torch.tensor(cands, device=R.dev); rnd = random.Random(seed)
    cut = int(.8 * len(train)); tr, va = train[:cut], train[cut:]

    def bucket(lg):
        lp = lg.log_softmax(-1); q = lp[:, c]; rest = torch.log1p(-q.exp().sum(-1).clamp(max=1 - 1e-6)); return torch.cat([q, rest[:, None]], -1)

    for _ in range(epochs):
        rnd.shuffle(tr)
        for i in range(0, len(tr), bs):
            P = tr[i:i + bs]; U = torch.linalg.qr(W)[0]; dl = torch.cat([p["xa"] - p["xb"] for p in P]).to(R.dev)
            lg = R.run([p["B"] for p in P], layer, place(P, (dl @ U) @ U.T, d, R.dev)); tgt = bucket(torch.stack([p["la"] for p in P]).to(R.dev))
            loss = (tgt.exp() * (tgt - bucket(lg))).sum(-1).mean()
            opt.zero_grad(); (loss * 512).backward(); opt.step()                    # Adam ignores the scale; it protects half precision
    U = torch.linalg.qr(W)[0].detach(); ok = 0
    with torch.no_grad():
        for i in range(0, len(va), bs):
            P = va[i:i + bs]; dl = torch.cat([p["xa"] - p["xb"] for p in P]).to(R.dev)
            ok += (R.run([p["B"] for p in P], layer, place(P, (dl @ U) @ U.T, d, R.dev)).argmax(-1).cpu() == torch.tensor([p["a"] for p in P])).sum().item()
    return U, ok / max(1, len(va))


def score(lg, P, dev):
    a = torch.tensor([p["a"] for p in P], device=dev); b = torch.tensor([p["b"] for p in P], device=dev); i = torch.arange(len(P), device=dev)
    return (lg[i, a] - lg[i, b]).tolist(), (lg.argmax(-1) == a).tolist()


def evaluate(R, test, layer, U, saes, d, bs):
    """Per step: direct and SAE-routed effects and flips, gains (pooled, last token, effect-weighted), share from new latents."""
    dev = R.dev; pr = lambda x: (x @ U) @ U.T; rec = {}
    acc = lambda k, v: rec.setdefault(k, []).extend(v); S = {}
    add = lambda k, v: S.__setitem__(k, S.get(k, 0.0) + float(v))
    for i in range(0, len(test), bs):
        P = test[i:i + bs]; ids = [p["B"] for p in P]
        xb = torch.cat([p["xb"] for p in P]).to(dev); dl = torch.cat([p["xa"] for p in P]).to(dev) - xb; ud = pr(dl)
        base, _ = score(torch.stack([p["lb"] for p in P]).to(dev), P, dev)
        L = [len(p["xb"]) for p in P]; last = torch.tensor(np.cumsum(L) - 1, device=dev)

        def eff(delta, key):
            with torch.no_grad():
                D, fl = score(R.run(ids, layer, place(P, delta, d, dev)), P, dev)
            acc(key + ("eff",), [x - y for x, y in zip(D, base)]); acc(key + ("flip",), fl)

        # effect weights: gradient of the answer logit difference, averaged along the direct patch
        G = torch.zeros_like(xb)
        for t in (.1, .3, .5, .7, .9):
            v = (t * ud).detach().requires_grad_(True); lg = R.run(ids, layer, place(P, v, d, dev))
            a = torch.tensor([p["a"] for p in P], device=dev); b = torch.tensor([p["b"] for p in P], device=dev); j = torch.arange(len(P), device=dev)
            G += torch.autograd.grad((lg[j, a] - lg[j, b]).sum() * 64, v)[0].float() / 320
        eff(dl, ("full", "dir", 1.0))
        for p in STEPS:
            eff(p * ud, ("U", "dir", p))
        with torch.no_grad():
            for s in saes:
                fb = s.encode(xb); rb = s.decode(fb)
                add((s.name, "err"), ((xb - rb) ** 2).sum()); add((s.name, "var"), ((xb - xb.mean(0)) ** 2).sum()); add((s.name, "l0"), (fb > 0).sum()); add((s.name, "n"), len(xb))
                eff(s(xb + dl) - rb, ("full", s.name, 1.0))
                for p in STEPS:
                    f = s.encode(xb + p * dl); r = pr((f - fb) @ s.Wd); eff(r, ("U", s.name, p)); q = p * ud
                    add((s.name, p, "num"), (r * q).sum()); add((s.name, p, "den"), (q * q).sum())
                    add((s.name, p, "numL"), (r[last] * q[last]).sum()); add((s.name, p, "denL"), (q[last] ** 2).sum())
                    add((s.name, p, "numG"), (r * G).sum()); add((s.name, p, "denG"), (q * G).sum())
                    new = (f > 0) & (fb <= 0); add((s.name, p, "new"), (pr((f * new) @ s.Wd) * q).sum())
    return {k: float(np.mean(v)) for k, v in rec.items()}, S


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B-Base"); ap.add_argument("--layers", type=int, nargs="+", default=[4, 8, 12, 16, 20, 24])
    ap.add_argument("--sae", nargs="+", default=["k50=Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50::layer{L}.sae.pt:50", "k100=Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100::layer{L}.sae.pt:100"])
    ap.add_argument("--tasks", nargs="+", default=list(TASKS)); ap.add_argument("--n-train", type=int, default=300); ap.add_argument("--n-test", type=int, default=150)
    ap.add_argument("--rank", type=int, default=8); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"]); ap.add_argument("--out", default="gain_sweep_out")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); lf = open(out / "log.txt", "a")

    def log(*x):
        print(*x, flush=True); print(*x, file=lf, flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    native_bf16 = dev == "cuda" and torch.cuda.get_device_capability()[0] >= 8               # RTX 20xx cards only emulate bfloat16
    dt = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}.get(a.dtype) or (torch.float32 if dev == "cpu" else torch.bfloat16 if native_bf16 else torch.float16)
    tok = AutoTokenizer.from_pretrained(a.model); load = AutoModelForCausalLM.from_pretrained
    try:
        m = load(a.model, dtype=dt)
    except TypeError:                                                                        # older transformers
        m = load(a.model, torch_dtype=dt)
    m = m.to(dev).eval(); m.requires_grad_(False)
    R = Runner(m, tok, dev); d = m.config.hidden_size; tag = Path(a.model).name.lower(); log(time.strftime("%F %T"), "model", a.model, "dtype", dt, "device", dev, "d", d, "args", vars(a))
    done = set()
    if (out / "cells.csv").exists():
        q = pd.read_csv(out / "cells.csv"); done = set(zip(q.task, q.layer))
    for task in a.tasks:
        if all((task, L) in done for L in a.layers): continue
        pairs, tried = make_pairs(R, task, a.n_train + a.n_test, 0, a.bs)
        log(f"{task}: {len(pairs)} pairs kept of {tried} tried")
        if len(pairs) < a.n_train + a.n_test:
            log(f"  SKIPPED {task}: the model does not solve enough prompts"); continue
        for L in a.layers:
            if (task, L) in done: continue
            t0 = time.time(); cache(R, pairs, L, a.bs); train, test = pairs[:a.n_train], pairs[a.n_train:]
            if not all(torch.isfinite(p["la"]).all() for p in pairs): sys.exit("Non-finite logits: rerun with --dtype float32")
            saes = [SAE(s, L, d, dev) for s in a.sae]; E, Q, val = [], [], []
            for sd in range(a.seeds):
                U, v = fit_das(R, list(train), L, a.rank, d, 1000 * L + sd, a.epochs, a.bs, a.lr); e, S = evaluate(R, test, L, U, saes, d, a.bs); E.append(e); Q.append(S); val.append(v)
            e = {k: np.mean([x[k] for x in E]) for k in E[0]}; S = {k: np.mean([x[k] for x in Q]) for k in Q[0]}
            clean = float(np.mean([float(p["la"][p["a"]] - p["la"][p["b"]] - p["lb"][p["a"]] + p["lb"][p["b"]]) for p in test])); rows, steps = [], []
            for s in saes:
                nm = f"L{L}_{tag}_{s.name}"; fvu = S[(s.name, "err")] / S[(s.name, "var")]
                if fvu > .6: log(f"  WARNING {nm}: FVU {fvu:.2f} on task tokens. Check the SAE's hook point and format before trusting this row.")
                r = dict(exp="GS", task=task, layer=L, dictionary=nm, addon="none", family="das8v2_kl", role="canonical", n_pairs=len(test), n_seeds=a.seeds, das_val=np.mean(val), effect_full=e[("full", "dir", 1.0, "eff")], effect_clean=clean, fvu_task=fvu, l0_task=S[(s.name, "l0")] / S[(s.name, "n")],
                         cap_full=e[("full", s.name, 1.0, "eff")] / e[("full", "dir", 1.0, "eff")], flip_true_full=e[("full", "dir", 1.0, "flip")], flip_feat_full=e[("full", s.name, 1.0, "flip")])
                for p in STEPS:
                    ed, es = e[("U", "dir", p, "eff")], e[("U", s.name, p, "eff")]; k = f"{round(100 * p)}"
                    r |= {f"cap_{k}": es / ed, f"effect_U_{k}": ed, f"flip_true_{k}": e[("U", "dir", p, "flip")], f"flip_feat_{k}": e[("U", s.name, p, "flip")]}
                    g = lambda x: S[(s.name, p, "num" + x)] / S[(s.name, p, "den" + x)]
                    steps.append(dict(task=task, layer=L, dictionary=nm, p=p, direct=ed, sae=es, capture=es / ed, gain=g(""), gain_last=g("L"), gain_effect_weighted=g("G"), new_latent_share=S[(s.name, p, "new")] / S[(s.name, p, "num")], flip_true=e[("U", "dir", p, "flip")], flip_feat=e[("U", s.name, p, "flip")]))
                    if p == 1.0: r |= dict(gain=g(""), gain_last=g("L"), gain_effect_weighted=g("G"))
                r |= dict(share_U=r["effect_U_100"] / r["effect_full"], rise2=r["cap_200"] - r["cap_25"]); rows.append(r)
                log(f"  {nm} {task}: DAS val {np.mean(val):.2f} share_U {r['share_U']:.2f} | capture {r['cap_100']:.2f} gain {r['gain']:.2f} effect-weighted {r['gain_effect_weighted']:.2f} full {r['cap_full']:.2f} FVU {fvu:.2f} | cap at 1/4, 1/2, 2: {r['cap_25']:.2f} {r['cap_50']:.2f} {r['cap_200']:.2f} | gain at 1/2, 2: {steps[-7]['gain_effect_weighted']:.2f} {steps[-1]['gain_effect_weighted']:.2f}")
            for f, x in (("cells.csv", rows), ("steps.csv", steps)):
                pd.DataFrame(x).to_csv(out / f, mode="a", header=not (out / f).exists(), index=False)
            log(f"  layer {L} done in {time.time() - t0:.0f} s"); del saes
            if dev == "cuda": torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
