"""The task subspace U: rank-r distributed alignment search (Geiger et al., 2024)."""
import random

import torch

from model import place


def fit_das(R, train, layer, rank, d, seed, epochs, bs, lr):
    g = torch.Generator().manual_seed(seed); W = torch.nn.Parameter(torch.linalg.qr(torch.randn(d, rank, generator=g))[0].to(R.dev)); opt = torch.optim.Adam([W], lr=lr)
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
