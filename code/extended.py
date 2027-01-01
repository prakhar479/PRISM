"""The extended measurements, for one model, layer, task and SAE set. One GPU.

On top of run.py this gives: error baselines (FVU of the difference, FVU inside U, FVU and loss increase on generic
text), the gain from the gradient at the start of the path, the change in answer probability, latent-level edits with
and without gradients, the full difference, and an untrained subspace (top principal components of the differences).
Also accepts the natural-sentence tasks country_capital and number_agreement.

  python code/extended.py --model google/gemma-2-9b --layer 20 --task ioi_control \\
      --sae "sparse=google/gemma-scope-9b-pt-res::layer_20/width_16k/average_l0_36/params.npz"
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model import Model, cache, place
from natural import natural_pairs
from run import STEPS, score
from saes import SAE
from subspace import fit_das
from tasks import TASKS, make_pairs

PATH_T = (.02, .1, .3, .5, .7, .9)        # .02: gradient at the start; the other five are averaged into the effect weights
KS = (5, 20, 100)                          # number of latents in the latent-level edits
NATURAL = ("country_capital", "number_agreement")


def per_pair(x, lengths):
    """Sum a (tokens, ...) tensor over the tokens of each pair."""
    return torch.stack([c.sum(0) for c in x.split(lengths)])


def path_grad(R, ids, layer, P, delta, d, t):
    """Gradient of the answer logit difference with respect to the patch, at a fraction t of it."""
    v = (t * delta).detach().requires_grad_(True); lg = R.run(ids, layer, place(P, v, d, R.dev))
    a = torch.tensor([p["a"] for p in P], device=R.dev); b = torch.tensor([p["b"] for p in P], device=R.dev)
    j = torch.arange(len(P), device=R.dev)
    return torch.autograd.grad((lg[j, a] - lg[j, b]).sum() * 64, v)[0].float() / 64


def evaluate(R, test, train, layer, U, saes, d, bs, seed, pca=False):
    """One row per (SAE, route, p, pair). Routes: U_direct / U = along the subspace, directly / through the SAE;
    full_direct / full = the whole difference; top<k> / fix<k> = only k latents (chosen by gradient / without)."""
    dev = R.dev; pr = lambda x: (x @ U) @ U.T; rows = []
    with torch.no_grad():                                        # gradient-free latent sets, from the training pairs
        total = [0.0] * len(saes)
        for i in range(0, len(train), bs):
            P = train[i:i + bs]; xa = torch.cat([p["xa"] for p in P]).to(dev); xb = torch.cat([p["xb"] for p in P]).to(dev)
            for k, s in enumerate(saes):
                total[k] = total[k] + (s.encode(xa) - s.encode(xb)).abs().sum(0) * s.Wd.norm(dim=1)
        fixed = [t.argsort(descending=True) for t in total]
    mean_b = torch.cat([p["xb"] for p in test]).mean(0).to(dev)  # centre for FVU on task tokens

    for i0 in range(0, len(test), bs):
        P = test[i0:i0 + bs]; ids = [p["B"] for p in P]; lens = [len(p["xb"]) for p in P]
        xb = torch.cat([p["xb"] for p in P]).to(dev); dl = torch.cat([p["xa"] for p in P]).to(dev) - xb; ud = pr(dl)
        lb = torch.stack([p["lb"] for p in P]).float().to(dev); base, _ = score(lb, P, dev)
        answer = torch.tensor([p["a"] for p in P], device=dev); j = torch.arange(len(P), device=dev)
        base_prob = lb.softmax(-1)[j, answer]
        G = {"U": {}, "full": {}}
        for t in PATH_T:
            G["U"][t] = path_grad(R, ids, layer, P, ud, d, t)
            if not pca:
                G["full"][t] = path_grad(R, ids, layer, P, dl, d, t)
        Gm = None if pca else sum(G["full"][t] for t in PATH_T[1:]) / 5

        def emit(sae, route, p, delta, target, grads, extra=None):
            with torch.no_grad():
                lg = R.run(ids, layer, place(P, delta, d, dev)); D, flips = score(lg, P, dev)
                prob = lg.softmax(-1)[j, answer]
            if pca:
                route = {"U_direct": "P_direct", "U": "P"}[route]
            cols = dict(eff=[x - y for x, y in zip(D, base)], flip=[int(v) for v in flips], dprob=(prob - base_prob).tolist(),
                        rq=per_pair((delta * target).sum(-1), lens).tolist(), rr=per_pair((delta ** 2).sum(-1), lens).tolist(),
                        qq=per_pair((target ** 2).sum(-1), lens).tolist())
            for t in PATH_T:
                cols[f"n{t}"] = per_pair((grads[t] * delta).sum(-1), lens).tolist()
                cols[f"d{t}"] = per_pair((grads[t] * target).sum(-1), lens).tolist()
            cols |= extra or {}
            rows.extend(dict(seed=seed, dictionary=sae, route=route, p=p, pair=i0 + n, **{k: v[n] for k, v in cols.items()})
                        for n in range(len(P)))

        for p in STEPS:
            emit("-", "U_direct", p, p * ud, p * ud, G["U"])
            if not pca:
                emit("-", "full_direct", p, p * dl, p * dl, G["full"])
        for k, s in enumerate(saes):
            with torch.no_grad():
                fb = s.encode(xb); rb = s.decode(fb); fa = s.encode(xb + dl); df = fa - fb
                recon = dict(err=per_pair(((xb - rb) ** 2).sum(-1), lens).tolist(), ntok=lens,
                             l0=per_pair((fb > 0).sum(-1).float(), lens).tolist(),
                             var=per_pair(((xb - mean_b) ** 2).sum(-1), lens).tolist())
            if not pca:
                emit(s.name, "full", 1.0, s.decode(fa) - rb, dl, G["full"], recon)
            for p in STEPS:
                with torch.no_grad():
                    f = s.encode(xb + p * dl); r = pr((f - fb) @ s.Wd)
                    new = per_pair((pr((f * ((f > 0) & (fb <= 0))) @ s.Wd) * (p * ud)).sum(-1), lens).tolist()
                emit(s.name, "U", p, r, p * ud, G["U"], dict(new=new))
            if pca:
                continue
            with torch.no_grad():                                # attribution of latent j: <gradient, df_j * decoder_j>
                attr = df * (Gm @ s.Wd.T)
                order = torch.cat([per_pair(c, [len(c)]) for c in attr.split(lens)]).argsort(1, descending=True)
            for n in KS:
                for name, chosen in ((f"top{n}", [order[m, :n] for m in range(len(P))]), (f"fix{n}", [fixed[k][:n]] * len(P))):
                    with torch.no_grad():
                        delta = torch.cat([c[:, idx] @ s.Wd[idx] for c, idx in zip(df.split(lens), chosen)])
                    emit(s.name, name, 1.0, delta, dl, G["full"])
    return rows


def generic_rows(R, texts, layer, saes):
    """FVU on generic text, and the loss increase when the layer's output is replaced by the reconstruction."""
    base = R.m.model if hasattr(R.m, "model") else R.m.base_model
    cap = getattr(R.m.config, "final_logit_softcapping", None)
    acc = {s.name: np.zeros(4) for s in saes}; total = 0.0; ntok = 0        # error, sum of squares, loss, clean loss

    def run(t, hook):
        handle = R.layers[layer].register_forward_hook(hook)
        try:
            out = base(input_ids=t, use_cache=False).last_hidden_state
        finally:
            handle.remove()
        lg = R.m.lm_head(out[:, :-1]).float()
        if cap:
            lg = cap * torch.tanh(lg / cap)
        return -lg.log_softmax(-1).gather(2, t[:, 1:, None]).mean().item()

    with torch.no_grad():
        for ids in texts:
            t = torch.tensor([ids], device=R.dev); got = {}
            clean = run(t, lambda m, i, o: got.update(h=(o[0] if isinstance(o, tuple) else o).float()))
            h = got["h"]; x = h[:, 1:].reshape(-1, h.shape[-1]); total = total + x.sum(0).double().cpu(); ntok += len(x)
            for s in saes:
                xh = s(x)

                def splice(m, i, o):                             # the first token is kept and not counted
                    out = o[0] if isinstance(o, tuple) else o
                    new = out.clone(); new[:, 1:] = xh.reshape(out[:, 1:].shape).to(out.dtype)
                    return (new,) + tuple(o[1:]) if isinstance(o, tuple) else new

                acc[s.name] += [((x - xh) ** 2).sum().item(), (x ** 2).sum().item(), run(t, splice), clean]
    rows = []
    for s in saes:
        err, squares, loss, clean = acc[s.name]; var = squares - (total ** 2).sum().item() / ntok
        rows.append(dict(seed=0, dictionary=s.name, route="generic", p=1.0, pair=-1, fvu_generic=err / var,
                         ce_delta=(loss - clean) / len(texts)))
    return rows


def summarise(df, saes, test, n_seeds, das_val):
    """One row per SAE (cells) and per SAE and step (steps), averaged over pairs and subspace fits."""
    ev = df[df.route != "generic"]
    m = ev.groupby(["dictionary", "route", "p"]).sum(numeric_only=True); n = ev.groupby(["dictionary", "route", "p"]).size()
    grad = lambda row, k: sum(row[f"{k}{t}"] for t in PATH_T[1:])
    eff = lambda s, r, p: m.loc[(s, r, p), "eff"] / n.loc[(s, r, p)]
    clean = float(np.mean([float(x["la"][x["a"]] - x["la"][x["b"]] - x["lb"][x["a"]] + x["lb"][x["b"]]) for x in test]))
    cells, steps = [], []
    for s in saes:
        full = m.loc[(s.name, "full", 1.0)]; g = df[(df.route == "generic") & (df.dictionary == s.name)]
        r = dict(sae=s.name, n_pairs=len(test), n_seeds=n_seeds, das_val=das_val, effect_full=eff("-", "full_direct", 1.0),
                 effect_clean=clean, fvu_task=full["err"] / full["var"], l0_task=full["l0"] / full["ntok"],
                 fvu_diff=(full["rr"] - 2 * full["rq"] + full["qq"]) / full["qq"],
                 cap_full=eff(s.name, "full", 1.0) / eff("-", "full_direct", 1.0),
                 fvu_generic=g.fvu_generic.iloc[0] if len(g) else np.nan, ce_delta_generic=g.ce_delta.iloc[0] if len(g) else np.nan)
        for route in [f"{a}{k}" for a in ("top", "fix") for k in KS]:
            r[f"cap_{route}"] = eff(s.name, route, 1.0) / eff("-", "full_direct", 1.0)
        for p in STEPS:
            k = f"{round(100 * p)}"; x = m.loc[(s.name, "U", p)]; ed, es = eff("-", "U_direct", p), eff(s.name, "U", p)
            r |= {f"cap_{k}": es / ed, f"effect_U_{k}": ed, f"flip_true_{k}": m.loc[("-", "U_direct", p), "flip"] / n.loc[("-", "U_direct", p)],
                  f"flip_feat_{k}": x["flip"] / n.loc[(s.name, "U", p)]}
            gains = dict(gain=x["rq"] / x["qq"], gain_effect_weighted=grad(x, "n") / grad(x, "d"), gain_start=x["n0.02"] / x["d0.02"],
                         fvu_U=(x["rr"] - 2 * x["rq"] + x["qq"]) / x["qq"])
            steps.append(dict(sae_name=s.name, p=p, direct=ed, sae=es, capture=es / ed, new_latent_share=x["new"] / x["rq"], **gains))
            if p == 1.0:
                r |= gains
        r["share_U"] = r["effect_U_100"] / r["effect_full"]
        prob = lambda s_, route: m.loc[(s_, route, 1.0), "dprob"] / n.loc[(s_, route, 1.0)]
        r["cap_prob"] = prob(s.name, "U") / prob("-", "U_direct")
        x = m.loc[(s.name, "P", 1.0)]; ed = eff("-", "P_direct", 1.0)
        r |= dict(pca_cap=eff(s.name, "P", 1.0) / ed, pca_share=ed / r["effect_full"], pca_gain=x["rq"] / x["qq"],
                  pca_gain_w=grad(x, "n") / grad(x, "d"), pca_fvu_U=(x["rr"] - 2 * x["rq"] + x["qq"]) / x["qq"])
        cells.append(r)
    return cells, steps


def generic_text(tok, n=64, length=128):
    from datasets import load_dataset
    rows = []
    for text in load_dataset("NeelNanda/pile-10k", split="train")["text"]:
        ids = tok(text)["input_ids"][:length]
        if len(ids) == length:
            rows.append(ids)
        if len(rows) == n:
            break
    return rows


def measure(R, train, test, layer, saes, d, texts, rank=8, seeds=3, epochs=10, lr=1e-2, bs=16, das_bs=4):
    rows, vals = [], []
    for seed in range(seeds):
        U, val = fit_das(R, list(train), layer, rank, d, 1000 * layer + seed, epochs, das_bs, lr); vals.append(val)
        rows += evaluate(R, test, train, layer, U, saes, d, bs, seed)
        if seed == 0:
            rows += generic_rows(R, texts, layer, saes)
    diffs = torch.cat([p["xa"] - p["xb"] for p in train]).to(R.dev).float()       # a subspace not trained on the output
    V = torch.linalg.eigh(diffs.T @ diffs)[1][:, -rank:].contiguous()
    rows += evaluate(R, test, train, layer, V, saes, d, bs, 0, pca=True)
    df = pd.DataFrame(rows)
    return df, summarise(df, saes, test, seeds, float(np.mean(vals)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True); ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--task", required=True, choices=list(TASKS) + list(NATURAL))
    ap.add_argument("--sae", nargs="+", required=True, help="NAME=repo::file[:k], see saes.py")
    ap.add_argument("--n-train", type=int, default=300); ap.add_argument("--n-test", type=int, default=150)
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--out", default="out")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    m = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=getattr(torch, a.dtype) if dev == "cuda" else torch.float32)
    m = m.to(dev).eval(); m.requires_grad_(False)
    R = Model(m, tok, dev); d = m.config.hidden_size
    if a.task in NATURAL:
        train, test = natural_pairs(R, a.task, a.n_train, a.n_test, a.bs)
    else:
        pairs, _ = make_pairs(R, a.task, a.n_train + a.n_test, 0, a.bs); train, test = pairs[:a.n_train], pairs[a.n_train:]
    cache(R, train + test, a.layer, a.bs)
    saes = [SAE(s, a.layer, d, dev) for s in a.sae]
    df, (cells, steps) = measure(R, train, test, a.layer, saes, d, generic_text(tok), bs=a.bs)
    df.to_csv(out / "per_pair.csv.gz", index=False)
    pd.DataFrame(cells).to_csv(out / "cells.csv", index=False); pd.DataFrame(steps).to_csv(out / "steps.csv", index=False)
    print(pd.DataFrame(cells)[["sae", "share_U", "cap_100", "gain_effect_weighted", "fvu_U"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
