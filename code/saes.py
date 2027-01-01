"""Load the four SAE formats used here: Gemma Scope (.npz), Gemma Scope 2 (.safetensors), Qwen-Scope (.pt, TopK) and
the SAEBench dictionary_learning checkpoints (ae.pt). All take raw residual activations.

Spec: NAME=repo_or_folder::file[:k]      {L} in the file name is replaced by the layer.
      SAEBench: NAME=repo::path/to/ae.pt#ARCH  with ARCH in standard, p_anneal, topk, batchtopk, matryoshka, jumprelu, gated
"""
import sys
from pathlib import Path

import numpy as np
import torch


def _fetch(where, name):
    path = Path(where) / name
    if not path.exists():
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(where, name))
    return path


def _from_saebench(t, arch):
    """Return (encoder [d, n], decoder [n, d], encoder bias, decoder bias, threshold, k, gated-magnitude terms)."""
    mag = None; k = None
    if arch in ("standard", "p_anneal", "topk", "batchtopk"):
        We, be, Wd = t["encoder.weight"], t["encoder.bias"], t["decoder.weight"].T
        c = t["bias"] if arch in ("standard", "p_anneal") else t["b_dec"]
        be = be - We @ c
        th = torch.zeros_like(be)
        if arch == "topk":
            k = int(t["k"])
        elif arch == "batchtopk":
            th = torch.full_like(be, max(0.0, float(t["threshold"])))
    elif arch in ("matryoshka", "jumprelu"):
        We, Wd, be, c = t["W_enc"].T, t["W_dec"], t["b_enc"], t["b_dec"]
        if arch == "matryoshka":                      # subtracts the decoder bias before encoding
            be = be - We @ c
            th = torch.full_like(be, max(0.0, float(t["threshold"])))
        else:
            th = t["threshold"].clamp_min(0.0)
    elif arch == "gated":
        We, Wd, c = t["encoder.weight"], t["decoder.weight"].T, t["decoder_bias"]
        shift = We @ c; scale = torch.exp(t["r_mag"])
        be = t["gate_bias"] - shift; th = torch.zeros_like(be); mag = (scale, t["mag_bias"] - scale * shift)
    else:
        sys.exit(f"unknown SAEBench architecture {arch}")
    return We.T, Wd, be, c, th, k, mag


class SAE:
    def __init__(self, spec, layer, d_model, device):
        self.name, rest = spec.split("=", 1)
        where, pattern = rest.split("::")
        pattern, _, arch = pattern.partition("#")
        k = None
        if ":" in pattern:
            pattern, k = pattern.rsplit(":", 1); k = int(k)
        path = _fetch(where, pattern.replace("{L}", str(layer)))
        if path.suffix == ".npz":
            t = {k_: torch.from_numpy(v) for k_, v in np.load(path).items()}
        elif path.suffix == ".safetensors":
            from safetensors.torch import load_file
            t = load_file(str(path))
        else:
            t = torch.load(path, map_location="cpu", weights_only=True)
        t = t.get("state_dict", t)
        t = {n: (v.float() if v.is_floating_point() else v).to(device) for n, v in t.items() if torch.is_tensor(v)}
        self.mag = None
        if arch:
            self.We, self.Wd, self.be, self.bd, self.th, self.k, self.mag = _from_saebench(t, arch)
        else:
            t = {n.lower(): v for n, v in t.items()}
            self.We = t["w_enc"] if t["w_enc"].shape[0] == d_model else t["w_enc"].T      # (d_model, n)
            self.Wd = t["w_dec"] if t["w_dec"].shape[1] == d_model else t["w_dec"].T      # (n, d_model)
            self.be, self.bd, self.th, self.k = t["b_enc"], t["b_dec"], t.get("threshold"), k
            if self.th is None and k is None:
                sys.exit(f"{self.name}: no threshold in the file, so give k at the end of the spec (...:50)")

    def encode(self, x):
        h = x @ self.We
        z = h + self.be
        if self.mag is not None:                       # gated
            return (z > 0) * torch.relu(h * self.mag[0] + self.mag[1])
        if self.k:
            if self.th is not None:                    # dictionary_learning TopK applies ReLU first
                z = torch.relu(z)
            v, i = z.topk(self.k, -1)
            return torch.zeros_like(z).scatter_(-1, i, v)
        return z * (z > self.th)

    def decode(self, f):
        return f @ self.Wd + self.bd

    def __call__(self, x):
        return self.decode(self.encode(x))
