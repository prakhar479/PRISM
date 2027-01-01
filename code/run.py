"""Measure capture, flips and gains for one model, layer, task and SAE set. One GPU.

  python code/run.py --model Qwen/Qwen3-1.7B-Base --layers 12 --tasks entity_track \\
      --sae "k50=Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50::layer{L}.sae.pt:50"
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model import Model, cache, place
from saes import SAE
from subspace import fit_das
from tasks import TASKS, make_pairs

STEPS = [.05, .1, .15, .2, .25, .35, .5, .6, .75, 1.0, 1.25, 1.5, 2.0]
T_GRID = (.1, .3, .5, .7, .9)          # points on the direct patch where the effect weights are averaged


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
        for t in T_GRID:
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
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B-Base"); ap.add_argument("--layers", type=int, nargs="+", default=[12])
    ap.add_argument("--sae", nargs="+", required=True, help="NAME=repo_or_dir::file[{L}][:k]")
    ap.add_argument("--tasks", nargs="+", default=list(TASKS)); ap.add_argument("--n-train", type=int, default=300); ap.add_argument("--n-test", type=int, default=150)
    ap.add_argument("--rank", type=int, default=8); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"]); ap.add_argument("--out", default="out")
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
    R = Model(m, tok, dev); d = m.config.hidden_size; tag = Path(a.model).name.lower(); log(time.strftime("%F %T"), "model", a.model, "dtype", dt, "device", dev, "d", d, "args", vars(a))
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
                r = dict(task=task, layer=L, dictionary=nm, n_pairs=len(test), n_seeds=a.seeds, das_val=np.mean(val), effect_full=e[("full", "dir", 1.0, "eff")], effect_clean=clean, fvu_task=fvu, l0_task=S[(s.name, "l0")] / S[(s.name, "n")],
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
