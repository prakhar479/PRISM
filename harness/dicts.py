"""Dictionaries beyond Gemma Scope's JumpReLU SAEs (breadth pilot, docs/PILOT_BREADTH_PLAN.md: P2, P4, P6, P8).

Every dictionary is used through harness.sae.decompose (stage 2, fidelity, spans), so all experiments see one arithmetic:
    x_hat, eps = x - x_hat, l0
Kinds (the container is the pilot's latent-major JumpReLUSAE: W_enc_T [n, d], b_enc [n], threshold [n], W_dec [n, d], b_dec [d]):
    jumprelu   z = x W_enc + b_enc, f = z * 1[z > threshold]    (Gemma Scope / SAEBench JumpReLU; ReLU SAEs are threshold 0;
                                                                 BatchTopK at inference is one global threshold)
    topk       f = TopK_k(ReLU(z)) per row                          (SAEBench TopK; k latents per token)
    gated      z = x W_gate; f = 1[z + b_gate > 0] * ReLU(mag_scale * z + b_mag)
Any pre-encoder subtraction of b_dec (dictionary_learning: encoder(x - b_dec)) is folded into the encoder bias at load time,
so b_enc here always multiplies raw x.
Wrappers:
    AddonDict  x_hat' = x_hat + A(x, eps), eps' = eps - A    (P4/P6): 'lin' A = [x, 1] W (ridge of eps on x: the linearly
               predictable error, Engels et al.), 'pcx<r>' A = eps P_r with P_r the top-r eigenvectors of the uncentered second
               moment of x (the dense low-rank 'scaffold' of Deng et al.; pcx1 = the massive-activation direction alone).
    Batch 2 (docs/NEXT_BATCH_PLAN.md, H1 / H2): the correction is a k-dimensional piece of the error.
      var<k> / fis<k> / sens<k> / rnd<k>   A = [x, 1] W P_U, the ridge predictor of eps from x restricted to the k-dim subspace U
               chosen by error variance (top eigenvectors of Cov eps), by output sensitivity alone (top eigenvectors of the
               generic-text Fisher F of harness/sensitivity.py), by both (top eigenvectors of sym(Cov(eps) F): the directions
               where unrepaired error costs most), or at random;
      ovar / ofis / osens / ornd <k>       the same subspaces as ORACLE projections A = eps P_U (the true error, no predictor):
               an upper bound that separates 'wrong subspace' from 'badly predicted';
      clin     A = [f, 1] W2: the decoder refit by ridge on the frozen codes f (is the missing part linear in the codes?);
      mlp<h> / cmlp<h>   A = a one-hidden-layer GELU network of x (mlp) or of the codes (cmlp): the nonlinear references.
Identifiers: DictId extends SAEId. Gemma Scope dictionaries keep SAEId's key and to_dict() exactly, so cached stage-2 outputs
of earlier runs stay valid; other sources are named in configs/dict_registry.yaml or trained by scripts/train_dictionary.py.
"""
from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import torch

from harness.sae import SAE_REPO, SAEId, SparseCodes, parse_width

REPO_ROOT = Path(__file__).resolve().parents[1]
REGISTRY = REPO_ROOT / "configs" / "dict_registry.yaml"
ADDON_LAMBDA = 1e-2            # ridge strength for 'lin', relative to the mean diagonal of X^T X
ADDON_MAX_ROWS = 262_144       # generic rows an add-on is fitted on (the first shards of the generic set)
KINDS = ("jumprelu", "topk", "gated")


# --------------------------------------------------------------------------- add-on names
_ADDON_RE = re.compile(r"^(?:(lin)|(clin)|(gaind?|dgain|mgain)|(mlp|cmlp)(\d+)|(o?)(var|fis|wsens|sens|rnd|pcx)(\d+)(?:s(\d+))?)$")
BAND_KINDS = ("mslin", "nrslin", "fslin", "hslin", "h2slin")                        # slin controls (batch 7), all fitted like slin
CODE_RIDGE_KINDS = ("clin", "zlin", "slin", "nslin") + BAND_KINDS
_ADDON2_RE = re.compile(r"^(?:(linxh|zlin|rlin|slin|plin|iso|isot|nslin|mslin|nrslin|fslin|hslin|h2slin)|thr(\d{1,3})|linr(\d{1,4}))$")
SUBSPACE_KINDS = ("var", "fis", "sens", "wsens", "rnd")
GAIN_KINDS = ("gain", "gaind", "dgain", "mgain")


def parse_addon(mode: str) -> dict:
    """'lin' | 'clin' | 'gain' | 'gaind' | 'mlp<h>' | 'cmlp<h>' | '[o](var|fis|sens|wsens|rnd)<k>' | 'rnd<k>s<draw>' | 'pcx<r>' ->
    {kind, k, oracle, needs_F, needs_codes, draw}. pcx is an oracle projection (eps P_r) by construction; k >= 1; `s<draw>` (random
    subspaces only) is another independent draw: rnd32s1 .. rnd32s4 are the null's replicates.
    gain / gaind: a SCALAR gain g on the reconstruction about its generic mean, x_hat' = x_hat + (g - 1)(x_hat - m): g fitted by regression of
    x on x_hat over generic tokens (gain) or of generic differences between two tokens (gaind): the minimal 'the reconstruction is too short'
    correction (batch 3: the mid-depth capture dip is largely a gain deficit on small differences).
    linr<k> (batch 6): lin truncated to rank k (SVD of the fitted d x d map, lin's bias): how many dimensions does the repair need?
    iso (batch 7): the ISOTROPIC re-insertion x_hat + alpha (x - m), alpha = tr(W_lin) / d (a scalar gain on x, not on x_hat; lin's mean correction): the control for 'lin just puts a fraction of x back'.
    nslin (batch 7): ridge on the NEGATIVE pre-activations relu(-z), the capacity control for slin (equally dense, equally a function of x, but NOT what the threshold discards).
    plin (batch 6): lin applied to the x of ANOTHER row (a 37-row shift): the same marginal correction, decoupled from this token: is lin's effect the information in THIS token's x?
    rlin (batch 5): the NULL of lin: a random d x d map with the same Frobenius norm as lin's (and lin's mean correction): reinjecting a linear function of x of the same size
    that has not been fitted to the error (is lin's effect mechanical?).
    slin (batch 6): ridge on the SUB-threshold positive pre-activations only (what the dead zone discards). NOTE zlin (all pre-activations z = x W_enc + b) is an affine
    function of x, so it is algebraically `lin`: batch 5 showed zlin == lin to 0.01 in every cell; the informative contrast is clin (active codes) vs slin (sub-threshold part).
    linxh / zlin / thr<p> (batch 5, 'information or calibration?'): linxh = ridge of eps on the RECONSTRUCTION x_hat (a function of the codes only: the matched control of
    lin, which reads x); zlin = ridge of eps on the dense PRE-ACTIVATIONS z = x W_enc + b (sub-threshold information included; clin reads only the active codes);
    thr<p> = decode with the JumpReLU thresholds scaled to p % (thr0 = ReLU, thr100 = the dictionary itself); nothing is fitted.
    dgain / mgain (batch 5): the same on differences of two tokens but with a PER-DIMENSION gain (x_hat' = x_hat + (g - 1) * (x_hat - m), g in R^d) or a full
    d x d linear map (x_hat' = x_hat + (x_hat - m) A, A = M - I, M the ridge regression of dx on dx_hat): is the deficit a scalar, a per-axis or a structured effect?"""
    m2 = _ADDON2_RE.match(mode or "")
    if m2:                                                      # batch 5: linxh | zlin | thr<percent>
        kind = m2.group(1) or ("thr" if m2.group(2) is not None else "linr")
        pct = int(m2.group(2) if m2.group(2) is not None else m2.group(3) or 0)
        if kind == "thr" and not 0 <= pct <= 100:
            raise ValueError(f"thr<percent> needs 0 <= percent <= 100, got {mode!r}")
        if kind == "linr" and pct < 1:
            raise ValueError(f"linr<k> needs k >= 1, got {mode!r}")
        return {"kind": kind, "k": pct, "oracle": False, "needs_F": False, "needs_codes": kind in ("zlin", "slin", "nslin", "thr") + BAND_KINDS, "draw": 0}
    m = _ADDON_RE.match(mode or "")
    bad = (not m or (m.group(8) is not None and int(m.group(8)) < 1) or (m.group(5) is not None and int(m.group(5)) < 1)
           or (m.group(9) is not None and m.group(7) != "rnd"))
    if bad:
        raise ValueError(f"unknown addon {mode!r} (lin | clin | gain | gaind | mlp<h> | cmlp<h> | [o]var|fis|sens|wsens|rnd<k> | rnd<k>s<draw> | pcx<r>)")
    draw = int(m.group(9) or 0)
    if m.group(1):
        kind, k, oracle = "lin", 0, False
    elif m.group(2):
        kind, k, oracle = "clin", 0, False
    elif m.group(3):
        kind, k, oracle = m.group(3), 0, False
    elif m.group(4):
        kind, k, oracle = m.group(4), int(m.group(5)), False
    else:
        kind, k = m.group(7), int(m.group(8))
        oracle = bool(m.group(6)) or kind == "pcx"
    return {"kind": kind, "k": k, "oracle": oracle, "needs_F": kind in ("fis", "sens", "wsens"),
            "needs_codes": kind in ("clin", "cmlp"), "draw": draw}


# --------------------------------------------------------------------------- identifiers
@dataclass(frozen=True)
class DictId(SAEId):
    source: str = "gemma_scope"            # gemma_scope | registry | trained
    name: str = ""                         # registry / trained dictionary name
    arch: str = "jumprelu"                 # loader format (registry): see load_registry_dict
    files: Tuple[str, ...] = ()            # files in `repo` (registry)
    addon: str = ""                        # '' | 'lin' | 'pcx<r>'

    @property
    def base_key(self) -> str:
        return SAEId.key.fget(self) if self.source == "gemma_scope" else f"L{self.layer}_{self.name}"

    @property
    def key(self) -> str:
        return self.base_key + (f"__{self.addon}" if self.addon else "")

    @property
    def path_in_repo(self) -> str:
        return SAEId.path_in_repo.fget(self) if self.source == "gemma_scope" else (self.files[0] if self.files else "")

    def repo_files(self) -> Tuple[Tuple[str, str, Optional[str]], ...]:
        """(repo, file, revision) to download; trained dictionaries have none (they live in the cache)."""
        if self.source == "gemma_scope":
            return ((self.repo, self.path_in_repo, self.revision),)
        if self.source == "registry":
            return tuple((self.repo, f, self.revision) for f in self.files)
        return ()

    def base(self) -> "DictId":
        return dataclasses.replace(self, addon="")

    def to_dict(self) -> dict:
        d = asdict(self)
        if self.source == "gemma_scope" and not self.addon:
            return {k: d[k] for k in ("layer", "width", "l0", "repo", "revision")}     # = SAEId.to_dict(): old cache keys
        d["files"] = list(self.files)
        return d


def load_registry(path: Optional[Path] = None) -> Dict[str, dict]:
    """configs/dict_registry.yaml (HL_DICT_REGISTRY overrides the path; tests use it)."""
    import os
    import yaml
    path = Path(path or os.environ.get("HL_DICT_REGISTRY") or REGISTRY)
    if not Path(path).exists():
        return {}
    d = yaml.safe_load(Path(path).read_text()) or {}
    return dict(d.get("dictionaries") or {})


def resolve(layer: int, spec, inventory: dict, sae_revision: Optional[str], registry: Optional[dict] = None) -> DictId:
    """A cell's SAESpec -> DictId. spec.dict names a registry or trained dictionary; otherwise Gemma Scope (width, l0 rule)."""
    name = getattr(spec, "dict", None)
    addon = getattr(spec, "addon", None) or ""
    if addon:
        parse_addon(addon)
    if not name:
        did = DictId(layer, spec.width, spec.resolve(layer, inventory), revision=sae_revision)
    elif name.startswith("trained:"):
        nm = name.split(":", 1)[1]
        did = DictId(layer, spec.width, int(spec.l0 or 0), repo="", revision=None, source="trained", name=nm, arch="npz")
    else:
        reg = registry if registry is not None else load_registry()
        if name not in reg:
            raise ValueError(f"dictionary {name!r} is not in {REGISTRY.name}")
        e = reg[name]
        if int(e["layer"]) != int(layer):
            raise ValueError(f"dictionary {name} is for layer {e['layer']}, cell is at layer {layer}")
        did = DictId(layer, str(e["width"]), int(e.get("l0") or 0), repo=e["repo"], revision=e["revision"], source="registry",
                     name=name, arch=e["arch"], files=tuple(e["files"]))
    return dataclasses.replace(did, addon=addon) if addon else did


# --------------------------------------------------------------------------- containers
def _jumprelu_cls():
    from src.models.sae_loader import JumpReLUSAE
    return JumpReLUSAE


class Dictionary(_jumprelu_cls()):
    """JumpReLUSAE plus a kind. kind 'jumprelu' uses harness.sae's own arithmetic (no custom hooks); 'topk' and 'gated' carry
    decompose_rows / encode_active."""

    def __init__(self, W_enc_T, b_enc, threshold, W_dec, b_dec, width, layer, sae_id=None, kind: str = "jumprelu",
                 k: Optional[int] = None, mag_scale: Optional[torch.Tensor] = None, b_mag: Optional[torch.Tensor] = None):
        super().__init__(W_enc_T, b_enc, threshold, W_dec, b_dec, width, layer, sae_id)
        if kind not in KINDS:
            raise ValueError(f"kind {kind}")
        self.kind, self.k, self.mag_scale, self.b_mag = kind, k, mag_scale, b_mag
        if kind == "topk" and not k:
            raise ValueError("topk needs k")
        if kind == "gated" and (mag_scale is None or b_mag is None):
            raise ValueError("gated needs mag_scale and b_mag")
        if kind != "jumprelu":
            self.decompose_rows = self._decompose_rows
            self.encode_active = self._encode_active

    def to_device(self, device):
        super().to_device(device)
        for a in ("mag_scale", "b_mag"):
            if getattr(self, a) is not None:
                setattr(self, a, getattr(self, a).to(device))
        return self

    # ---- arithmetic for topk / gated (pure, chunked over rows; latents in blocks for gated)
    def _on(self, device) -> dict:
        """The weights on `device`, moved once per decompose / encode call (not once per row chunk)."""
        w = {"We": self.W_enc_T.to(device), "be": self.b_enc.to(device), "Wd": self.W_dec.to(device)}
        if self.kind == "gated":
            w.update(ms=self.mag_scale.to(device), bm=self.b_mag.to(device))
        return w

    def _codes(self, xw: torch.Tensor, w: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        """(values [R, m], latent ids [R, m]) of the active latents of rows xw (m = k for topk; padded with 0 for gated)."""
        z = xw @ w["We"].T
        if self.kind == "topk":
            post = torch.relu(z + w["be"])
            v, i = torch.topk(post, min(int(self.k), post.shape[-1]), dim=-1)
            return v, i
        f = (z + w["be"] > 0) * torch.relu(w["ms"] * z + w["bm"])
        m = int((f != 0).sum(-1).max().item()) if len(f) else 0
        v, i = torch.topk(f, max(1, m), dim=-1)
        return v, i

    def _row_step(self, rows: int) -> int:
        """Rows per chunk: ~256 MiB per [rows, n_latents] float32 buffer, four of them alive at once (pre-activations,
        post / gated codes, the top-k copy, the dense code matrix of the reconstruction)."""
        n = self.W_enc_T.shape[0]
        return max(1, min(rows, (256 * 2 ** 20) // max(1, n * 4 * 4)))

    @torch.inference_mode()
    def _decompose_rows(self, X: torch.Tensor, block_latents=None, device=None):
        device = torch.device(device) if device is not None else self.W_enc_T.device
        x32 = X.reshape(-1, X.shape[-1]).to(device, torch.float32)
        xw = x32.to(self.W_enc_T.dtype)
        w = self._on(device)
        Wd = w["Wd"].float()
        x_hat = torch.zeros_like(x32)
        l0 = torch.zeros(len(x32), dtype=torch.long, device=device)
        rb = self._row_step(len(x32))
        for r in range(0, len(x32), rb):
            v, i = self._codes(xw[r:r + rb], w)
            v = v.float()
            l0[r:r + rb] = (v > 0).sum(-1)
            # dense codes [rows, n] @ W_dec: memory is rows x n (budgeted by _row_step). Gathering W_dec[i] instead is
            # rows x m x d_model, which for a high-L0 gated SAE (m = the chunk's max L0) asked for 14 GiB on an 11 GB card
            f = torch.zeros(len(v), Wd.shape[0], device=device, dtype=torch.float32).scatter_(1, i, v)
            x_hat[r:r + rb] = f @ Wd
            del f
        x_hat += self.b_dec.to(device).float()
        shape = X.shape
        return x_hat.reshape(shape), (x32 - x_hat).reshape(shape), l0.reshape(shape[:-1])

    @torch.inference_mode()
    def _encode_active(self, X: torch.Tensor, block_latents=None, device=None) -> SparseCodes:
        device = torch.device(device) if device is not None else self.W_enc_T.device
        xw = X.reshape(-1, X.shape[-1]).to(device, self.W_enc_T.dtype)
        rows, cols, zs = [], [], []
        w = self._on(device)
        rb = self._row_step(len(xw))
        for r in range(0, len(xw), rb):
            v, i = self._codes(xw[r:r + rb], w)
            keep = v > 0
            rr = torch.arange(r, r + len(v), device=device)[:, None].expand_as(v)
            rows.append(rr[keep].cpu())
            cols.append(i[keep].cpu())
            zs.append(v[keep].float().cpu())
        cat = lambda xs, dt: torch.cat(xs) if xs else torch.zeros(0, dtype=dt)
        z = cat(zs, torch.float32)
        return SparseCodes(cat(rows, torch.long), cat(cols, torch.long), z, torch.zeros_like(z), len(xw), 1.0)


class AddonDict:
    """base dictionary + a correction fitted on generic text (see module doc). Codes are the base's."""

    def __init__(self, base, mode: str, W: torch.Tensor, c: Optional[torch.Tensor] = None, info: Optional[dict] = None,
                 extra: Optional[Dict[str, torch.Tensor]] = None):
        self.base, self.mode, self.W, self.c, self.info = base, mode, W.float(), (None if c is None else c.float()), info or {}
        self.extra = {k: v.float() for k, v in (extra or {}).items()}
        self.spec = parse_addon(mode)
        self.width, self.layer = getattr(base, "width", "?"), getattr(base, "layer", -1)
        self.streamed = False
        if self.spec["needs_codes"] and (not hasattr(base, "W_enc_T") or getattr(base, "kind", "jumprelu") != "jumprelu"):
            raise ValueError(f"add-on {mode} needs a JumpReLU base (it reads the codes z * 1[z > threshold])")
        if getattr(base, "encode_active", None) is not None:      # TopK / gated base: its own active codes; a JumpReLU base
            self.encode_active = base.encode_active               # goes through encode_sparse (alpha_min kept, z > thr filter)

    @property
    def b_dec(self):
        return self.base.b_dec

    @property
    def b_enc(self):
        return self.base.b_enc

    @property
    def threshold(self):
        return self.base.threshold

    @property
    def W_dec(self):
        return self.base.W_dec

    @property
    def W_enc_T(self):
        return self.base.W_enc_T

    def to_device(self, device):
        self.base.to_device(device)
        self.W = self.W.to(device)
        if self.c is not None:
            self.c = self.c.to(device)
        self.extra = {k: v.to(device) for k, v in self.extra.items()}
        return self

    def codes(self, x32: torch.Tensor) -> torch.Tensor:
        """Dense JumpReLU codes f = z * 1[z > threshold] of rows x32 [R, d] (the arithmetic of harness.sae.decompose)."""
        b = self.base
        We, be, th = b.W_enc_T.to(x32.device), b.b_enc.to(x32.device), b.threshold.to(x32.device)
        z = x32.to(We.dtype) @ We.T + be
        return (z * (z > th)).float()

    def preacts(self, x32: torch.Tensor) -> torch.Tensor:
        """Dense pre-activations z = x W_enc + b_enc of rows x32 [R, d] (all latents, sub-threshold ones included)."""
        b = self.base
        We, be = b.W_enc_T.to(x32.device), b.b_enc.to(x32.device)
        return (x32.to(We.dtype) @ We.T + be).float()

    def negacts(self, x32: torch.Tensor) -> torch.Tensor:
        """relu(-z): the negative pre-activations (the control for subacts: as dense, as much a function of x, but not what a JumpReLU's threshold discards)."""
        return torch.relu(-self.preacts(x32))

    def bandacts(self, x32: torch.Tensor, kind: str) -> torch.Tensor:
        """Controls for slin (batch 7), ridge-fitted exactly like slin: mslin = the MIRROR band z in [-theta, 0); hslin / h2slin = the sub-threshold band restricted to a random half of the latents / its complement; nrslin = the NEAR half (theta/2, theta]; fslin = the FAR half (0, theta/2]."""
        z = self.preacts(x32)
        th = self.base.threshold.to(x32.device)
        if kind in ("hslin", "h2slin"):                       # random half of the latents (fixed seed) / its complement: the capacity control with the SAME sub-threshold band
            half = torch.rand(z.shape[-1], generator=torch.Generator().manual_seed(20261209)) < 0.5
            half = (half if kind == "hslin" else ~half).to(z.device)
            return z * ((z > 0) & (z <= th) & half)
        m = {"mslin": (z < 0) & (z >= -th), "nrslin": (z > th / 2) & (z <= th), "fslin": (z > 0) & (z <= th / 2)}[kind]
        return z * m

    def subacts(self, x32: torch.Tensor) -> torch.Tensor:
        """The SUB-threshold positive pre-activations z 1[0 < z <= threshold] (exactly what the JumpReLU zeroes and a thr<p> decode would switch on)."""
        z = self.preacts(x32)
        th = self.base.threshold.to(x32.device)
        return z * ((z > 0) & (z <= th))

    def _rows_step(self) -> int:
        n = int(self.base.W_enc_T.shape[0]) if self.spec["needs_codes"] else int(self.W.shape[0])
        return max(1, (256 * 2 ** 20) // max(1, n * 4 * 3))

    def addon(self, x32: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        sp, W = self.spec, self.W.to(x32.device)
        if sp["oracle"]:
            return eps @ W                                # pcx / o<kind><k>: W = U U^T applied to the TRUE error
        if sp["kind"] in GAIN_KINDS:
            xh = x32 - eps                                # a gain about the generic mean of the reconstruction (W = [[g]], c = m)
            if sp["kind"] == "mgain":                     # W = A (d x d): x_hat' = x_hat + (x_hat - m) A
                return (xh - self.c.to(x32.device)) @ W
            if sp["kind"] == "dgain":                     # W = [[g_1 .. g_d]]
                return (W[0] - 1.0) * (xh - self.c.to(x32.device))
            return (W[0, 0] - 1.0) * (xh - self.c.to(x32.device))
        if sp["kind"] == "linxh":                         # W d x d on the reconstruction: x_hat' = x_hat + x_hat W + c
            return (x32 - eps) @ W + self.c.to(x32.device)
        if sp["kind"] == "plin":                          # lin's map on the x of a different row (shift 37): same distribution, no relation to this token
            return torch.roll(x32, 37, 0) @ W + self.c.to(x32.device)
        if sp["kind"] in ("lin", "rlin", "linr", "iso", "isot") + SUBSPACE_KINDS:
            return x32 @ W + self.c.to(x32.device)        # lin / rlin / linr: W d x d; var / fis / sens / wsens / rnd: W = W_lin U U^T (predictor)
        out = torch.empty_like(x32)
        step = self._rows_step()
        for a in range(0, len(x32), step):
            xs = x32[a:a + step]
            if sp["kind"] == "thr":                        # decode the SUB-threshold part back in: (f_p - f_1) W_dec, f_p = z 1[z > p thr]
                b = self.base
                z = xs.to(b.W_enc_T.dtype) @ b.W_enc_T.to(xs.device).T + b.b_enc.to(xs.device)
                th = b.threshold.to(xs.device)
                d_f = (z * (z > th * (sp["k"] / 100.0))).float() - (z * (z > th)).float()
                out[a:a + step] = d_f @ b.W_dec.to(xs.device).float()
                continue
            f = (self.preacts(xs) if sp["kind"] == "zlin" else self.subacts(xs) if sp["kind"] == "slin" else self.negacts(xs) if sp["kind"] == "nslin" else self.bandacts(xs, sp["kind"]) if sp["kind"] in BAND_KINDS else self.codes(xs)) if sp["needs_codes"] else xs
            if sp["kind"] in CODE_RIDGE_KINDS:
                out[a:a + step] = f @ W + self.c.to(x32.device)
            else:                                          # mlp / cmlp
                e = {k: v.to(x32.device) for k, v in self.extra.items()}
                h = torch.nn.functional.gelu((f / e["scale_in"]) @ W + e["b1"])
                out[a:a + step] = (h @ e["W2"] + e["b2"]) * e["scale_out"]
                if "Wl" in e:                              # mlp: the linear skip the network was trained on top of
                    out[a:a + step] += xs @ e["Wl"] + e["cl"]
        return out

    @torch.inference_mode()
    def decompose_rows(self, X: torch.Tensor, block_latents=None, device=None):
        from harness.sae import decompose
        xh, eps, l0 = decompose(self.base, X, block_latents=block_latents, device=device)
        x32 = X.reshape(-1, X.shape[-1]).to(xh.device, torch.float32)
        e2 = eps.reshape(-1, eps.shape[-1])
        a = self.addon(x32, e2).reshape(eps.shape)
        return xh + a, eps - a, l0



# --------------------------------------------------------------------------- add-on fitting (P4 / P6; batch 2)
def _moments(base, chunks, device, need_ee: bool):
    """Streaming float64 moments of (x, eps) over generic residual chunks: XtX, XtE, [EtE], sum x, sum eps, n."""
    from harness.sae import decompose
    XtX = XtE = EtE = sx = se = None
    n = 0
    for X in chunks:
        x = X.reshape(-1, X.shape[-1]).float()
        _, eps, _ = decompose(base, x, device=device)
        x64, e64 = x.to(eps.device).double(), eps.double()
        XtX = x64.T @ x64 if XtX is None else XtX + x64.T @ x64
        XtE = x64.T @ e64 if XtE is None else XtE + x64.T @ e64
        if need_ee:
            EtE = e64.T @ e64 if EtE is None else EtE + e64.T @ e64
        sx = x64.sum(0) if sx is None else sx + x64.sum(0)
        se = e64.sum(0) if se is None else se + e64.sum(0)
        n += len(x)
    if n == 0:
        raise ValueError("fit_addon: no rows")
    return XtX, XtE, EtE, sx, se, n


def _top_eigvecs(M: torch.Tensor, k: int) -> torch.Tensor:
    ev, V = torch.linalg.eigh(M.cpu().double())
    return V[:, torch.argsort(ev, descending=True)[:k]]


def error_subspace(kind: str, k: int, Cee: torch.Tensor, F: Optional[torch.Tensor], seed: int = 0) -> torch.Tensor:
    """U [d, k] orthonormal: var = top eigenvectors of Cov(eps); fis = of the Fisher F; sens = of sym(Cov(eps) F) (indefinite: the batch-2
    review showed it can remove NEGATIVE cost); wsens = of F^1/2 Cov(eps) F^1/2; rnd = Haar (`seed` selects the draw)."""
    d = Cee.shape[0]
    k = min(k, d)
    if kind == "var":
        return _top_eigvecs(Cee, k)
    if kind == "fis":
        return _top_eigvecs(F, k)
    if kind == "sens":
        S = Cee.cpu().double() @ F.cpu().double()
        return _top_eigvecs(0.5 * (S + S.T), k)
    if kind == "wsens":                       # eigenvectors of the PSD matrix F^1/2 Cov(eps) F^1/2 (the review's replacement for `sens`)
        ev, V = torch.linalg.eigh(F.cpu().double())
        Fh = (V * ev.clamp_min(0).sqrt()) @ V.T
        return _top_eigvecs(Fh @ Cee.cpu().double() @ Fh, k)
    g = torch.Generator().manual_seed(int(seed))
    Q, _ = torch.linalg.qr(torch.randn(d, k, generator=g, dtype=torch.float64))
    return Q


@torch.inference_mode()
def fit_addon(base, chunks: Iterable[torch.Tensor], mode: str, lam: float = ADDON_LAMBDA, device=None,
              F: Optional[torch.Tensor] = None, seed: int = 0) -> dict:
    """Fit the add-on map of `mode` from generic residual chunks [N, d] (one streaming pass, float64 sums).
    lin: W, c minimise sum |eps - x W - c|^2 + lam * mean(diag X^T X) * |W|^2 (bias not penalised).
    pcx<r>: W = U U^T with U the top-r eigenvectors of sum x x^T (uncentered).
    var / fis / sens / rnd <k>: U = error_subspace(...); W = W_lin U U^T, c = c_lin U U^T (the predictor of the k coefficients is
        the corresponding columns of the ridge solution: least squares decomposes per output direction); o<kind><k>: W = U U^T.
        fis / sens need F (the generic Fisher of harness.sensitivity); info records the share of Cov(eps) and of F in U and the
        predictor's R^2 on the generic fit rows.
    clin: W2, c2 = ridge of eps on the dense JumpReLU codes (the decoder refit on frozen codes).
    mlp<h> / cmlp<h>: one-hidden-layer GELU network eps ~ g(x) / g(codes), Adam, 10 % of rows held out for the reported R^2."""
    sp = parse_addon(mode)
    kind, k = sp["kind"], sp["k"]
    if sp["needs_F"] and F is None:
        raise ValueError(f"add-on {mode} needs the generic-text Fisher (scripts/fit_sensitivity.py) for layer {getattr(base, 'layer', '?')}")
    if kind in GAIN_KINDS:
        return _fit_gain(base, chunks, mode, device)
    if kind == "thr":                                       # nothing to fit: the map is the thresholds
        return {"W": torch.zeros(1, 1), "c": None, "info": {"mode": mode, "percent": k, "n_rows": 0}}
    if kind == "pcx":
        XtX = None
        n = 0
        for X in chunks:
            x64 = X.reshape(-1, X.shape[-1]).double()
            XtX = x64.T @ x64 if XtX is None else XtX + x64.T @ x64
            n += len(x64)
        if n == 0:
            raise ValueError("fit_addon: no rows")
        ev, V = torch.linalg.eigh((XtX / n).cpu())
        U = V[:, torch.argsort(ev, descending=True)[:k]]
        share = float(ev.sort(descending=True).values[:k].sum() / ev.sum())
        return {"W": (U @ U.T).float(), "c": None, "info": {"mode": mode, "n_rows": n, "rank": k, "second_moment_share": share}}
    if kind in CODE_RIDGE_KINDS + ("mlp", "cmlp"):
        return _fit_codes_or_mlp(base, chunks, mode, sp, lam, device, seed)
    # ---- linear-like: lin and the k-dimensional subspaces
    XtX, XtE, EtE, sx, se, n = _moments(base, chunks, device, need_ee=kind in SUBSPACE_KINDS or kind == "linxh")
    mx, me = sx / n, se / n
    C = XtX / n - torch.outer(mx, mx)                     # centered: the bias absorbs the means
    Ce = XtE / n - torch.outer(mx, me)
    reg = lam * float(torch.diagonal(C).mean())
    info = {"mode": mode, "n_rows": n, "lam": lam, "reg": reg}
    if not sp["oracle"] or kind == "lin":
        W = torch.linalg.solve(C + reg * torch.eye(C.shape[0], dtype=C.dtype, device=C.device), Ce)
        c = me - mx @ W
    if kind in ("lin", "plin"):
        return {"W": W.float().cpu(), "c": c.float().cpu(), "info": info}
    if kind in ("iso", "isot"):                            # scalar re-insertion of x. iso: alpha = tr(Ce)/(tr(C)+d reg), the scalar ridge of eps on x with lin's regularisation; isot: tr(W_lin)/d
        d = W.shape[0]
        alpha = float(torch.trace(W.cpu())) / d if kind == "isot" else float(torch.trace(Ce.cpu())) / (float(torch.trace(C.cpu())) + d * reg)
        Wi = alpha * torch.eye(d, dtype=W.dtype)
        info.update(alpha=alpha)
        return {"W": Wi.float(), "c": (me.cpu() - mx.cpu() @ Wi).float(), "info": info}
    if kind == "linr":                                     # rank-k truncation of lin's map (SVD), bias re-centred so the mean correction is unchanged
        Uw, Sw, Vh = torch.linalg.svd(W.cpu().double(), full_matrices=False)
        kk = min(k, len(Sw))
        Wk = (Uw[:, :kk] * Sw[:kk]) @ Vh[:kk]
        info.update(rank=kk, energy_kept=float((Sw[:kk] ** 2).sum() / (Sw ** 2).sum()))
        return {"W": Wk.float(), "c": (me.cpu() - mx.cpu() @ Wk).float(), "info": info}
    if kind == "rlin":                                     # same size, no fit: Gaussian map scaled to lin's Frobenius norm, bias keeping lin's mean correction
        g = torch.Generator().manual_seed(int(seed))
        G = torch.randn(W.shape, generator=g, dtype=W.dtype)
        Wr = G * (float(W.norm()) / float(G.norm()))
        info.update(frob=float(W.norm()))
        return {"W": Wr.float(), "c": (me - mx @ Wr.to(mx.device)).float().cpu(), "info": info}
    if kind == "linxh":                                    # eps on x_hat = x - eps: Cov(xh) = C - Ce - Ce^T + Cee, Cov(xh, eps) = Ce - Cee
        Cee = EtE / n - torch.outer(me, me)
        Cxh, Cxhe, mxh = C - Ce - Ce.T + Cee, Ce - Cee, mx - me
        reg_h = lam * float(torch.diagonal(Cxh).mean())
        Wh = torch.linalg.solve(Cxh + reg_h * torch.eye(Cxh.shape[0], dtype=Cxh.dtype, device=Cxh.device), Cxhe)
        info.update(reg=reg_h)
        return {"W": Wh.float().cpu(), "c": (me - mxh @ Wh).float().cpu(), "info": info}
    Cee = EtE / n - torch.outer(me, me)
    U = error_subspace(kind, k, Cee, F, seed=seed)
    P = (U @ U.T).cpu().double()
    Cee_c, tr = Cee.cpu().double(), float(torch.trace(Cee))
    info.update({"kind": kind, "k": int(U.shape[1]), "oracle": sp["oracle"], "eps_var_share": float(torch.trace(P @ Cee_c)) / tr})
    if F is not None:
        info["fisher_share"] = float(torch.trace(P @ F.cpu().double())) / float(torch.trace(F))
        info["cost_share"] = float(torch.trace(P @ (Cee_c @ F.cpu().double()))) / float(torch.trace(Cee_c @ F.cpu().double()))
    if sp["oracle"]:
        return {"W": P.float(), "c": None, "info": info}
    Wc, Cxe = W.cpu().double(), Ce.cpu().double()
    Cov_r = Cee_c - Wc.T @ Cxe - Cxe.T @ Wc + Wc.T @ C.cpu().double() @ Wc       # Cov(eps - x W)
    info["r2_predictor"] = 1.0 - float(torch.trace(P @ Cov_r)) / float(torch.trace(P @ Cee_c))
    return {"W": (W.cpu().double() @ P).float(), "c": (c.cpu().double() @ P).float(), "info": info}


def fit_addon_safe(base, make_chunks, mode: str, device=None, **kw) -> dict:
    """fit_addon with an out-of-memory fallback: a CUDA OOM (the 16k x 16k ridge, a network on a crowded card, a d x d solve) frees the cache and refits the
    add-on on the CPU (slower, never fatal); the base dictionary goes back to `device` afterwards. `make_chunks()` returns a fresh iterable (the first pass
    may have consumed part of the stream)."""
    from harness.device import empty_cache, is_oom
    try:
        return fit_addon(base, make_chunks(), mode, device=device, **kw)
    except Exception as e:                                   # noqa: BLE001 - only accelerator OOM is handled, everything else re-raises
        if not is_oom(e) or (device is not None and str(getattr(device, "type", device)).split(":")[0] == "cpu"):
            raise
        import logging
        logging.getLogger("harness").warning("add-on %s: out of memory on %s (%s): refitting on the CPU", mode, device, str(e).splitlines()[0][:120])
        del e
        empty_cache()
        try:
            return fit_addon(base, make_chunks(), mode, device=torch.device("cpu"), **kw)
        finally:
            if device is not None and hasattr(base, "to_device"):
                base.to_device(device)
                empty_cache()


def _fit_gain(base, chunks, mode: str, device) -> dict:
    """Scalar gain g and the reconstruction mean m over generic tokens. gain: g = <x - mx, xh - mxh> / |xh - mxh|^2 (token level; the usual
    shrinkage). gaind: the same on differences of two tokens (row i against row i + n/2 of the chunk: different documents), i.e. the gain on
    the SMALL DIFFERENCES that minimal-pair patching moves. Both are stored in the info; `mode` picks the one used."""
    from harness.sae import decompose
    num_t = den_t = num_d = den_d = 0.0
    sx = sxh = None
    n = 0
    Sdd = Sxd = pj = qj = None                       # dgain: per-dimension sums; mgain: dx_hat^T dx_hat and dx_hat^T dx (float64, on the device)
    for X in chunks:
        x = X.reshape(-1, X.shape[-1]).float()
        xh, _, _ = decompose(base, x, device=device)
        x, xh = x.to(xh.device).double(), xh.double()
        sx = x.sum(0) if sx is None else sx + x.sum(0)
        sxh = xh.sum(0) if sxh is None else sxh + xh.sum(0)
        n += len(x)
        h = len(x) // 2
        if h:
            dx, dxh = x[:h] - x[h:2 * h], xh[:h] - xh[h:2 * h]
            num_d += float((dx * dxh).sum())
            den_d += float((dxh * dxh).sum())
            if mode == "dgain":
                a_, b_ = (dx * dxh).sum(0), (dxh * dxh).sum(0)
                pj, qj = (a_, b_) if pj is None else (pj + a_, qj + b_)
            elif mode == "mgain":
                a_, b_ = dxh.T @ dxh, dxh.T @ dx
                Sdd, Sxd = (a_, b_) if Sdd is None else (Sdd + a_, Sxd + b_)
        num_t += float((x * xh).sum())
        den_t += float((xh * xh).sum())
    if n == 0:
        raise ValueError("fit_addon: no rows")
    mx, mxh = sx / n, sxh / n
    # token level on centered data: sum (x - mx)(xh - mxh) = sum x xh - n mx . mxh
    g_t = (num_t - n * float(mx @ mxh)) / max(1e-12, den_t - n * float(mxh @ mxh))
    g_d = num_d / max(1e-12, den_d)
    g = g_t if mode == "gain" else g_d
    info = {"mode": mode, "n_rows": n, "gain": float(g), "gain_token": float(g_t), "gain_diff": float(g_d)}
    if mode == "dgain":
        gj = (pj / qj.clamp_min(1e-12)).float().cpu()
        info.update(gain=float(gj.mean()), gain_min=float(gj.min()), gain_max=float(gj.max()))
        return {"W": gj[None, :], "c": mxh.float().cpu(), "info": info}
    if mode == "mgain":
        Sdd, Sxd = Sdd.cpu(), Sxd.cpu()
        d = Sdd.shape[0]
        reg = ADDON_LAMBDA * float(torch.diagonal(Sdd).mean())
        A = torch.linalg.solve(Sdd + reg * torch.eye(d, dtype=Sdd.dtype), Sxd - Sdd)       # ridge TOWARDS the identity map (A = 0), not towards M = 0
        info.update(gain=float(1.0 + torch.trace(A) / d), reg=reg)
        return {"W": A.float(), "c": mxh.float().cpu(), "info": info}
    return {"W": torch.tensor([[g]], dtype=torch.float32), "c": mxh.float().cpu(), "info": info}


@torch.inference_mode(False)                        # the networks train with autograd (fit_addon itself runs in inference mode)
def _fit_codes_or_mlp(base, chunks, mode: str, sp: dict, lam: float, device, seed: int) -> dict:
    """clin (ridge on codes) and mlp / cmlp (network on x / codes). The base must be JumpReLU for the codes-based ones."""
    from harness.device import empty_cache
    from harness.sae import decompose
    dev = torch.device(device) if device is not None else base.W_enc_T.device
    tmp = AddonDict(base, mode, torch.zeros(1, 1))                # only for .codes()
    tmp.to_device(dev) if hasattr(base, "to_device") and sp["needs_codes"] else None
    kind = sp["kind"]
    if kind in CODE_RIDGE_KINDS:
        n = int(base.W_enc_T.shape[0])
        FtF = torch.zeros(n, n, dtype=torch.float64, device=dev)          # accumulated in place: no n x n float64 temporaries
        FtE = sf = se = None
        rows = 0
        for X in chunks:
            x = X.reshape(-1, X.shape[-1]).float().to(dev)
            _, eps, _ = decompose(base, x, device=dev)
            step = max(1, (128 * 2 ** 20) // max(1, n * 4 * 3))
            for a in range(0, len(x), step):
                f = tmp.preacts(x[a:a + step]) if kind == "zlin" else tmp.subacts(x[a:a + step]) if kind == "slin" else tmp.negacts(x[a:a + step]) if kind == "nslin" else tmp.bandacts(x[a:a + step], kind) if kind in BAND_KINDS else tmp.codes(x[a:a + step])
                e = eps[a:a + step]
                FtF.add_(f.T @ f)                                          # float32 product, added into the float64 accumulator
                fte = (f.T @ e).double()
                FtE = fte if FtE is None else FtE + fte
                sf = f.double().sum(0) if sf is None else sf + f.double().sum(0)
                se = e.double().sum(0) if se is None else se + e.double().sum(0)
            rows += len(x)
        mf, me = sf / rows, se / rows
        C = FtF.cpu()                                                      # the O(n^3) solve runs on the host: no 2-3 x n^2 GPU peak
        del FtF
        empty_cache()
        C.div_(rows).addr_(mf.cpu(), mf.cpu(), alpha=-1.0)
        Ce = FtE.cpu() / rows - torch.outer(mf.cpu(), me.cpu())
        reg = lam * float(torch.diagonal(C).mean())
        C.diagonal().add_(reg)
        L = torch.linalg.cholesky(C)
        del C
        W2 = torch.cholesky_solve(Ce, L)
        c2 = me.cpu() - mf.cpu() @ W2
        return {"W": W2.float(), "c": c2.float(), "info": {"mode": mode, "n_rows": rows, "lam": lam, "reg": reg, "n_codes": n}}
    # mlp / cmlp: materialise (x, eps) on the CPU, train on the device
    xs, es = [], []
    for X in chunks:
        x = X.reshape(-1, X.shape[-1]).float()
        _, eps, _ = decompose(base, x.to(dev), device=dev)
        xs.append(x.cpu())
        es.append(eps.cpu())
    x, e = torch.cat(xs).clone(), torch.cat(es).clone()          # plain tensors: inference tensors cannot be saved for backward
    del xs, es                                                   # the per-chunk copies are never needed again (host RAM)
    N, d = x.shape
    e_full, skip = e, None
    if kind == "mlp":                                            # the network learns what the ridge predictor of x leaves: it can only improve on `lin`
        skip = _ridge_xe(x, e, lam, dev)
        e = e_full - (x @ skip[0] + skip[1])
    g = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(N, generator=g)
    n_val = max(1, N // 10)
    va, tr = perm[:n_val], perm[n_val:]
    h = int(sp["k"])
    n_in = int(base.W_enc_T.shape[0]) if sp["needs_codes"] else d
    with torch.no_grad():
        sample = x[tr[:2048]].to(dev)
        s_in = float((tmp.codes(sample) if sp["needs_codes"] else sample).pow(2).mean().sqrt()) + 1e-6
    s_out = float(e[tr[:20000]].pow(2).mean().sqrt()) + 1e-6
    torch.manual_seed(int(seed))
    W1 = (torch.randn(n_in, h, device=dev) / n_in ** 0.5).requires_grad_(True)
    b1 = torch.zeros(h, device=dev, requires_grad=True)
    W2 = (torch.randn(h, d, device=dev) / h ** 0.5 * 0.1).requires_grad_(True)
    b2 = e[tr].mean(0).to(dev).div(s_out).clone().requires_grad_(True)
    params = [W1, b1, W2, b2]
    opt = torch.optim.Adam(params, lr=1e-3)
    epochs, bs = (12 if kind == "mlp" else 20), 2048
    steps = epochs * max(1, (len(tr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    def fwd(xb):
        f = tmp.codes(xb) if sp["needs_codes"] else xb
        return torch.nn.functional.gelu((f / s_in) @ W1 + b1) @ W2 + b2

    with torch.enable_grad():
        for ep in range(epochs):
            order = tr[torch.randperm(len(tr), generator=g)]
            for a in range(0, len(order), bs):
                idx = order[a:a + bs]
                loss = (fwd(x[idx].to(dev)) - e[idx].to(dev) / s_out).pow(2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
    with torch.no_grad():
        num = den = 0.0
        mu = e_full[tr].mean(0).to(dev)
        for a in range(0, len(va), 4096):
            idx = va[a:a + 4096]
            xb, ev_ = x[idx].to(dev), e_full[idx].to(dev)
            pred = fwd(xb) * s_out
            if skip is not None:
                pred = pred + xb @ skip[0].to(dev) + skip[1].to(dev)
            num += float(((pred - ev_) ** 2).sum())
            den += float(((ev_ - mu) ** 2).sum())
    info = {"mode": mode, "n_rows": int(N), "hidden": h, "epochs": epochs, "r2_heldout": 1.0 - num / den, "scale_in": s_in, "scale_out": s_out}
    extra = {"b1": b1.detach().cpu(), "W2": W2.detach().cpu(), "b2": b2.detach().cpu(),
             "scale_in": torch.tensor(s_in), "scale_out": torch.tensor(s_out)}
    if skip is not None:
        extra.update({"Wl": skip[0], "cl": skip[1]})
        info["linear_skip"] = True
    return {"W": W1.detach().cpu(), "c": None, "extra": extra, "info": info}


def _ridge_xe(x: torch.Tensor, e: torch.Tensor, lam: float, dev, step: int = 32768):
    """(W [d, d], c [d]) float32 on the CPU: the ridge fit of e on x (as fit_addon's `lin`), accumulated in chunks on `dev`."""
    d = x.shape[1]
    XtX = torch.zeros(d, d, dtype=torch.float64, device=dev)
    XtE = torch.zeros(d, d, dtype=torch.float64, device=dev)
    sx = torch.zeros(d, dtype=torch.float64, device=dev)
    se = torch.zeros(d, dtype=torch.float64, device=dev)
    for a in range(0, len(x), step):
        xb, eb = x[a:a + step].to(dev).double(), e[a:a + step].to(dev).double()
        XtX += xb.T @ xb
        XtE += xb.T @ eb
        sx += xb.sum(0)
        se += eb.sum(0)
    n = len(x)
    mx, me = sx / n, se / n
    C = XtX / n - torch.outer(mx, mx)
    Ce = XtE / n - torch.outer(mx, me)
    reg = lam * float(torch.diagonal(C).mean())
    W = torch.linalg.solve(C + reg * torch.eye(d, dtype=C.dtype, device=dev), Ce)
    return W.float().cpu(), (me - mx @ W).float().cpu()


# --------------------------------------------------------------------------- loading
class SkipDictionary:
    """A dictionary with a trained AFFINE SKIP: x_hat(x) = x_hat_inner(x) + x W_skip (batch 10; scripts/train_dictionary.py --mode skipft). It wraps a plain
    Dictionary and exposes the same arithmetic, so `harness.sae.decompose` (stage 2, titration, steering) sees the skip like any other reconstruction.
    The codes (`encode_active`) are the inner dictionary's: the skip carries part of the signal outside the sparse code, which is the point of the control."""

    def __init__(self, inner: Dictionary, W_skip: torch.Tensor):
        self.inner, self.W_skip = inner, W_skip.float()          # [d, d]: x_hat += x @ W_skip
        self.kind = inner.kind

    def __getattr__(self, name):                                  # weights, thresholds, widths ... of the inner dictionary
        if name in ("inner", "W_skip"):
            raise AttributeError(name)
        return getattr(self.inner, name)

    def to_device(self, device):
        self.inner.to_device(device)
        self.W_skip = self.W_skip.to(device)
        return self

    def decompose_rows(self, X: torch.Tensor, block_latents=None, device=None):
        from harness.sae import decompose
        xh, _, l0 = decompose(self.inner, X, block_latents=block_latents, device=device)
        x32 = X.reshape(-1, X.shape[-1]).to(xh.device, torch.float32).reshape(xh.shape)
        xh = xh + (x32.reshape(-1, x32.shape[-1]) @ self.W_skip.to(xh.device)).reshape(xh.shape)
        return xh, x32 - xh, l0

    def encode_active(self, X: torch.Tensor, block_latents=None, device=None):
        return self.inner.encode_active(X, block_latents=block_latents, device=device)


def load_npz_dict(path, layer: int, width: str, dtype=torch.float32, sae_id: Optional[str] = None) -> Dictionary:
    """Our own params.npz (trained dictionaries; random test dictionaries): Gemma Scope's arrays (W_enc [d, n], W_dec [n, d],
    b_enc, b_dec, threshold) plus optional kind (str), k, mag_scale, b_mag."""
    with np.load(path, allow_pickle=False) as z:
        kind = str(z["kind"]) if "kind" in z.files else "jumprelu"
        t = lambda a: torch.from_numpy(np.ascontiguousarray(z[a])).to(dtype)
        n = z["W_dec"].shape[0]
        th = t("threshold") if "threshold" in z.files else torch.zeros(n, dtype=dtype)
        inner = Dictionary(t("W_enc").T.contiguous(), t("b_enc"), th, t("W_dec"), t("b_dec").float(), width, layer, sae_id,
                          kind=kind, k=int(z["k"]) if "k" in z.files else None,
                          mag_scale=t("mag_scale") if "mag_scale" in z.files else None,
                          b_mag=t("b_mag") if "b_mag" in z.files else None)
        return SkipDictionary(inner, torch.from_numpy(np.ascontiguousarray(z["W_skip"]))) if "W_skip" in z.files else inner


def save_npz_dict(path, d: Dictionary) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = {"W_enc": d.W_enc_T.float().T.cpu().numpy(), "W_dec": d.W_dec.float().cpu().numpy(), "b_enc": d.b_enc.float().cpu().numpy(),
           "b_dec": d.b_dec.float().cpu().numpy(), "threshold": d.threshold.float().cpu().numpy(), "kind": np.array(d.kind)}
    if d.k:
        arr["k"] = np.array(int(d.k))
    if d.mag_scale is not None:
        arr["mag_scale"], arr["b_mag"] = d.mag_scale.float().cpu().numpy(), d.b_mag.float().cpu().numpy()
    if getattr(d, "W_skip", None) is not None:
        arr["W_skip"] = d.W_skip.float().cpu().numpy()
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arr)
    tmp.replace(path)
    return path


def random_dict(d_model: int, d_sae: int, kind: str = "jumprelu", seed: int = 0, k: int = 8, thr: float = 0.05,
                layer: int = 0, width: str = "?") -> Dictionary:
    """A random dictionary of any kind (tests and tiny runs only)."""
    g = torch.Generator().manual_seed(seed)
    W_dec = torch.randn(d_sae, d_model, generator=g)
    W_dec /= W_dec.norm(dim=1, keepdim=True)
    W_enc_T = W_dec * 1.5
    b_enc = torch.randn(d_sae, generator=g) * 0.1
    th = thr * (0.5 + torch.rand(d_sae, generator=g))
    b_dec = torch.randn(d_model, generator=g) * 0.01
    if kind == "jumprelu":
        return Dictionary(W_enc_T, b_enc, th, W_dec, b_dec, width, layer, kind="jumprelu")
    if kind == "topk":
        return Dictionary(W_enc_T, b_enc, torch.zeros(d_sae), W_dec, b_dec, width, layer, kind="topk", k=k)
    return Dictionary(W_enc_T, b_enc, torch.zeros(d_sae), W_dec, b_dec, width, layer, kind="gated",
                      mag_scale=torch.exp(torch.randn(d_sae, generator=g) * 0.1), b_mag=torch.randn(d_sae, generator=g) * 0.1)


def trained_dir(cache_root: Path, name: str) -> Path:
    return Path(cache_root) / "trained_dicts" / name


def trained_digest(cache_root: Path, name: str) -> Optional[str]:
    """sha256 (16 hex) of a trained dictionary's params.npz, as recorded at training (None if it is not trained yet)."""
    d = trained_dir(cache_root, name)
    if not (d / "complete.json").exists():
        return None
    rec = json.loads((d / "complete.json").read_text())
    if rec.get("params_sha256"):
        return rec["params_sha256"][:16]
    import hashlib
    h = hashlib.sha256()
    with open(d / "params.npz", "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()[:16]


def load_trained(cache_root: Path, did: DictId, dtype=torch.float32) -> Dictionary:
    d = trained_dir(cache_root, did.name)
    if not (d / "complete.json").exists():
        raise FileNotFoundError(f"trained dictionary {did.name} is not complete in {d} (its training job must run first)")
    return load_npz_dict(d / "params.npz", did.layer, did.width, dtype, did.key)


def load_registry_dict(did: DictId, dtype=torch.float32) -> Dictionary:
    """Download (pinned revision) and convert a registry dictionary. Formats (`arch`):
        dl_<variant>   saprmarks/dictionary_learning checkpoints (ae.pt + config.json), variant one of
                       relu | topk | batchtopk | jumprelu | gated   (SAEBench, chanind Matryoshka-BatchTopK = batchtopk)
        gs2            Gemma Scope 2 JumpReLU (params.safetensors)
    """
    from huggingface_hub import hf_hub_download
    paths = [Path(hf_hub_download(did.repo, f, revision=did.revision)) for f in did.files]
    if did.arch.startswith("dl_"):
        from harness import dict_formats
        return dict_formats.from_dictionary_learning(paths, did.arch[3:], did.layer, did.width, did.key, dtype)
    if did.arch == "gs2":
        from harness import dict_formats
        return dict_formats.from_gemma_scope_2(paths, did.layer, did.width, did.key, dtype)
    raise ValueError(f"unknown registry arch {did.arch}")
