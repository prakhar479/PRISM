"""Run a causal language model with an addition to the output of one layer."""
import torch


class Model:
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
    """Lay the per-token vectors of a batch of pairs (from the first differing token on) into a (batch, positions, d) tensor."""
    n = max(len(p["B"]) for p in P); out = torch.zeros(len(P), n, d, device=dev)
    rows = [out[j, p["first"]:len(p["B"])] for j, p in enumerate(P)]
    if deltas.requires_grad:
        idx = torch.cat([torch.arange(p["first"], len(p["B"])) + j * n for j, p in enumerate(P)]).to(dev)
        return out.reshape(-1, d).index_put((idx,), deltas).reshape(len(P), n, d)
    k = 0
    for r in rows:
        r.copy_(deltas[k:k + len(r)]); k += len(r)
    return out
