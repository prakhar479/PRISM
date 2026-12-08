#!/usr/bin/env python
"""Batch 3 (docs/NEXT_BATCH3_PLAN.md, H-gain): the GAIN of a dictionary's reconstruction on minimal-pair differences, from cached activations.

    python scripts/gain_probe.py --config configs/batch3/P30.yaml                       # real pairs (the cell's test pairs)
    python scripts/gain_probe.py --config configs/batch3/PG.yaml --all-test              # placebo pairs (the answer does not change)
    python scripts/gain_probe.py --config <cfg> --tiny --smoke                           # tests

For each cell (task, layer, dictionary) and the test pairs, with dx = x_A - x_B and dxh = xhat_A - xhat_B over the patched span rows:
    gamma = sum <dxh, dx> / sum <dx, dx>             (1 = the reconstruction carries the difference at full size; < 1 = it is too short)
on (a) the whole difference, (b) random 8-dimensional subspaces (mean and sd over --n-random draws: the gain on a subspace that
carries nothing in particular), each for all rows, the final-token rows and the context rows. The mechanism review of batch 2 found
that capture of a DAS subspace tracks this gain, that the error along the subspace is attenuated signal, and that the deficit also
appears on random subspaces. Run on a PLACEBO set (people_cities_placebo: another person's city changes, the answer does not) it asks
whether the deficit is generic or tied to answer-relevant differences. Needs stages 1 and 2 of the config (spans and x_hat caches);
no model, no GPU. Output: <runs_root>/PG/<run>/{gain_probe.csv, manifest.json}."""
import argparse
import csv
import hashlib
import json
import logging
import os
import sys
import time
import types

import numpy as np

import _bootstrap  # noqa: F401

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
from harness import provenance
from harness.profile import REPO_ROOT, load_profile

log = logging.getLogger("harness")
FIELDS = ["task", "layer", "dict", "group", "n_pairs", "n_rows", "dx_energy_share", "gamma_whole", "gamma_rand_mean", "gamma_rand_sd",
          "gamma_rand_k", "cos_err_dx", "rel_dx_err", "gamma_both", "gamma_switch", "gamma_nothr", "n_both", "n_switch", "switch_energy_share",
          "gamma_U", "cos_U", "length_U", "n_U", "gamma_U_rowmed", "cos_U_rowmed", "u_energy_share", "atom_r2_k1", "atom_r2_k5", "atom_r2_k20", "atom_r2_rand_k5", "atom_r2_rand_k20", "atom_top1_cos"]


def gamma_stats(dx, dxh, rows_mask, n_random: int, k: int, seed: int):
    """Ratio-of-sums gain on the whole difference and on random k-dim subspaces, over the rows of `rows_mask` ([M] bool)."""
    import torch
    a, b = dx[rows_mask].double(), dxh[rows_mask].double()
    if len(a) == 0 or float((a * a).sum()) == 0.0:
        return dict(gamma_whole=np.nan, gamma_rand_mean=np.nan, gamma_rand_sd=np.nan, cos_err_dx=np.nan, rel_dx_err=np.nan)
    den = float((a * a).sum())
    whole = float((a * b).sum()) / den
    g = torch.Generator().manual_seed(seed)
    vals = []
    for _ in range(n_random):
        U = torch.linalg.qr(torch.randn(a.shape[1], k, generator=g, dtype=torch.float64))[0]
        pa, pb = a @ U, b @ U
        d = float((pa * pa).sum())
        vals.append(float((pa * pb).sum()) / d if d > 0 else np.nan)
    err = a - b
    cos = float((err * a).sum()) / max(1e-30, float(err.norm()) * float(a.norm()))
    return dict(gamma_whole=whole, gamma_rand_mean=float(np.nanmean(vals)), gamma_rand_sd=float(np.nanstd(vals)),
                cos_err_dx=cos, rel_dx_err=float(err.norm() / a.norm()))


def u_stats(dx, dxh, rows_mask, Us):
    """The same gain / cosine / length, but ALONG THE TASK'S DAS SUBSPACE: P = U U^T per fitted rotation U [d, r] (mean over the rotations). This is the linear
    part of what `capture` measures (feat_A_along_U writes P dx_hat where full_along_U writes P dx): batch-3 showed that gamma of the WHOLE difference does not explain
    object tracking (gamma ~ 1 at every layer while its capture dips to 0.37), so the subspace-restricted version is the one to compare with capture."""
    import torch
    a, b = dx[rows_mask].double(), dxh[rows_mask].double()
    out = []
    for U in Us:
        u = U.double()
        pa, pb = a @ u, b @ u
        den = float((pa * pa).sum())
        if den <= 0:
            continue
        num, nb = float((pa * pb).sum()), float((pb * pb).sum())
        pr = (pa * pb).sum(1)
        rden = (pa * pa).sum(1)
        ok = rden > 1e-3 * float(rden.mean())                    # rows where the true U-component is not negligible
        rcos = pr / ((rden * (pb * pb).sum(1)).clamp_min(1e-30)).sqrt()
        out.append((num / den, num / max(1e-30, (den * nb) ** 0.5), nb / den,
                    float((pr[ok] / rden[ok]).median()) if ok.any() else np.nan, float(rcos[ok].median()) if ok.any() else np.nan,
                    den / max(1e-30, float((a * a).sum()))))             # share of the true difference's energy that lies in U (random r-d subspace of R^d: r / d)
    if not out:
        return {}
    m = np.nanmean(out, axis=0)
    return dict(gamma_U=float(m[0]), cos_U=float(m[1]), length_U=float(m[2]), n_U=len(out), gamma_U_rowmed=float(m[3]), cos_U_rowmed=float(m[4]), u_energy_share=float(m[5]))


def atom_stats(sae, Us, ks=(1, 5, 20), n_rand: int = 20, seed: int = 0):
    """SPARSE EXPRESSIBILITY of the causal subspace: can each unit direction u of a fitted DAS rotation be written as a combination of a FEW decoder atoms?
    Orthogonal matching pursuit over the decoder rows W_dec [n, d] (normalised): atom_r2_k<k> = 1 - |u - A c|^2 for the k atoms picked (mean over the columns of all
    rotations); atom_top1_cos = max |cos(u, atom)|; the same for random unit directions (atom_r2_rand_k<k>: the baseline of a direction with no relation to the
    dictionary). A causal direction that is NOT sparsely expressible cannot be carried by a few active latents -- the direct test of 'the information is not in
    the features' at the level of the dictionary's atoms."""
    import torch
    W = sae.W_dec.detach().float().cpu()
    W = W / W.norm(dim=1, keepdim=True).clamp_min(1e-8)
    kmax = max(ks)

    def omp(u):
        r, sup, out = u.clone(), [], {}
        for step in range(kmax):
            sc = (W @ r).abs()
            if sup:
                sc[sup] = -1
            sup.append(int(sc.argmax()))
            A = W[sup].T
            c = torch.linalg.lstsq(A, u[:, None]).solution[:, 0]
            r = u - A @ c
            if step + 1 in ks:
                out[step + 1] = 1.0 - float(r.pow(2).sum())
        return out
    cols = [U[:, j].float().cpu() / U[:, j].float().norm().clamp_min(1e-8) for U in Us for j in range(U.shape[1])]
    if not cols:
        return {}
    res = [omp(u) for u in cols]
    g = torch.Generator().manual_seed(seed)
    rnd = [omp(torch.nn.functional.normalize(torch.randn(W.shape[1], generator=g), dim=0)) for _ in range(n_rand)]
    top1 = float(np.mean([float((W @ u).abs().max()) for u in cols]))
    f = lambda L, k: float(np.mean([x[k] for x in L]))
    return {"atom_r2_k1": f(res, 1), "atom_r2_k5": f(res, 5), "atom_r2_k20": f(res, 20), "atom_r2_rand_k5": f(rnd, 5), "atom_r2_rand_k20": f(rnd, 20),
            "atom_top1_cos": top1}


def switch_stats(sae, xa, xb, rows_mask, step: int = 1024):
    """Where does a JumpReLU reconstruction lose the SIZE of a difference? With z = x W_enc + b_enc and f = z 1[z > thr] on both sides of a pair:
        dxh = sum over latents active in BOTH of (f_A - f_B) W_dec   (magnitude change: 'both')
            + sum over latents active in ONE side of  +-f W_dec        (a latent switches on / off: 'switch')
    gamma_both / gamma_switch = <part, dx> / <dx, dx> (they add up to gamma_whole of the cell); gamma_nothr: the same gain with the THRESHOLD REMOVED
    (f = relu(z): the dead zone of the JumpReLU is what is switched off). n_both / n_switch: mean number of latents per row; switch_energy_share:
    |switch part|^2 / |dxh|^2. Needs a JumpReLU dictionary (W_enc_T [n, d], b_enc, threshold, W_dec [n, d]); everything on the CPU in float32."""
    import torch
    We, be, th, Wd = (sae.W_enc_T.detach().float().cpu(), sae.b_enc.detach().float().cpu(), sae.threshold.detach().float().cpu(),
                      sae.W_dec.detach().float().cpu())
    idx = torch.nonzero(rows_mask).flatten()
    num_b = num_s = num_0 = den = n_b = n_s = e_s = e_t = 0.0
    for a in range(0, len(idx), step):
        i = idx[a:a + step]
        x1, x2 = xa[i].float(), xb[i].float()
        z1, z2 = x1 @ We.T + be, x2 @ We.T + be
        a1, a2 = z1 > th, z2 > th
        f1, f2 = z1 * a1, z2 * a2
        both = a1 & a2
        d_both = ((f1 - f2) * both) @ Wd
        d_sw = ((f1 * (a1 & ~a2)) - (f2 * (a2 & ~a1))) @ Wd
        d_0 = (torch.relu(z1) - torch.relu(z2)) @ Wd
        dx = x1 - x2
        den += float((dx.double() ** 2).sum())
        num_b += float((d_both.double() * dx.double()).sum())
        num_s += float((d_sw.double() * dx.double()).sum())
        num_0 += float((d_0.double() * dx.double()).sum())
        n_b += float(both.sum())
        n_s += float((a1 ^ a2).sum())
        e_s += float((d_sw.double() ** 2).sum())
        e_t += float(((d_both + d_sw).double() ** 2).sum())
    n = max(1, len(idx))
    if den == 0.0:
        return {}
    return dict(gamma_both=num_b / den, gamma_switch=num_s / den, gamma_nothr=num_0 / den, n_both=n_b / n, n_switch=n_s / n,
                switch_energy_share=e_s / max(1e-30, e_t))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--profile", default=os.environ.get("HL_PROFILE", "server"))
    ap.add_argument("--all-test", action="store_true", help="every test row (placebo sets: the behavioural filter does not apply)")
    ap.add_argument("--n-random", type=int, default=20)
    ap.add_argument("--rank", type=int, default=8, help="dimension of the random subspaces")
    ap.add_argument("--smoke", action="store_true", help="the runner's smoke rows (same caches as a --smoke run)")
    ap.add_argument("--no-u", action="store_true", help="skip the along-the-DAS-subspace statistics (they read the cached rotations)")
    ap.add_argument("--no-switch", action="store_true", help="skip the switch / threshold decomposition (needs the dictionary weights)")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--only-sae", action="append", default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    import torch
    from harness import tasks as T
    from harness import families as F
    from harness.config import ExpConfig
    from harness.conditions import row_mask
    from harness.model import stages as S
    from harness.run import Runner, select_cells

    cfg = ExpConfig.load(a.config)
    if a.only_sae:
        import dataclasses
        cfg = dataclasses.replace(cfg, cells=select_cells(cfg.cells, a.only_sae))
    prof = load_profile("dev" if a.tiny else a.profile)
    prof.apply_env()
    args = types.SimpleNamespace(tiny=a.tiny, smoke=a.smoke, dry_run=False, finalize_only=False, cpu_only=True, worker=None, config=a.config,
                                 allow_dirty=a.allow_dirty)    # cpu_only: the queue runs this job with CUDA_VISIBLE_DEVICES empty (gpu: none); a 'cuda' profile must not be resolved
    R = Runner(cfg, prof, args)
    git = provenance.git_state()
    if git["dirty"] and not (a.allow_dirty or a.tiny):
        raise SystemExit("working tree is dirty: commit, or pass --allow-dirty")
    ident = {"exp": "PG", "config": cfg.exp_id, "config_hash": provenance.canonical_hash(cfg.to_dict()), "all_test": a.all_test,
             "n_random": a.n_random, "rank": a.rank, "tiny": a.tiny, "smoke": a.smoke}
    run_hash = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:12]
    run_dir = (REPO_ROOT / "tests" / "_tiny_runs" if a.tiny else prof.root("runs_root")) / "PG" / run_hash
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows_out = []
    for cell in cfg.cells:
        sid = R.sae_id(cell.layer, cell.sae)
        rows = R.rows[cell.task]
        if a.all_test:
            idx = [i for i, r in enumerate(rows) if r["split"] == "test"]
        else:
            _, fl = R.flags(cell.task)
            groups = F.expand(cell.task, cell.eval_families) if cell.eval_families else None
            sel = {f: T.select(rows, fl, "test", f, R.n_test, groups=groups, per_group=True) for f in cfg.filters}
            idx = sorted(set().union(*sel.values()), key=lambda i: (rows[i].get("family", "pilot"), rows[i]["rank"]))
        if len(idx) < 2:
            log.warning("%s L%d: %d usable test pairs: skipped", cell.task, cell.layer, len(idx))
            continue
        sp = S.load_spans(R.spans_entry(cell.task, cell.layer), rows, idx, R.sae_entry(cell.task, cell.layer, sid))
        sae = None                                              # the switch / threshold decomposition needs the bare JumpReLU dictionary (not an add-on cell)
        if not getattr(sid, "addon", "") and not R.is_composite(sid) and not a.no_switch:
            try:
                b_ = R.get_sae(sid)
                sae = b_ if getattr(b_, "kind", "jumprelu") == "jumprelu" and hasattr(b_, "W_enc_T") else None
            except Exception as ex:  # noqa: BLE001 - the decomposition is an extra: never block the gain numbers
                log.warning("%s L%d: no switch decomposition (%s)", cell.task, cell.layer, type(ex).__name__)
        Us = []                                                 # the cell's fitted DAS rotations (cached; never trained here)
        if cfg.directions and not a.no_u:
            try:
                from harness.config import das_rank
                R.finalizing = True
                bun = R.bundle(cell.task, cell.layer, sid, cell.fit_families)
                Us = [bun.dirs[e].r(das_rank(e)) for e in cfg.directions.estimators if e.startswith("das") and bun.dirs.get(e) is not None]
            except Exception as ex:  # noqa: BLE001 - an extra: the whole-difference numbers must still be written
                log.warning("%s L%d: no along-U statistics (%s: %s)", cell.task, cell.layer, type(ex).__name__, str(ex)[:120])
        dx, dxh = sp.x_A - sp.x_B, sp.xh_A - sp.xh_B
        last, ctx = row_mask(sp, "last")[:, 0] > 0, row_mask(sp, "ctx")[:, 0] > 0
        tot = float((dx.double() ** 2).sum())
        atom_cache = None
        for name, m in (("all", torch.ones_like(last)), ("ctx", ctx), ("last", last)):
            st = gamma_stats(dx, dxh, m, a.n_random, a.rank, seed=cell.layer * 131 + 7)
            sw = {}
            if sae is not None:
                try:
                    sw = switch_stats(sae, sp.x_A, sp.x_B, m)
                except Exception as ex:  # noqa: BLE001 - an extra: the gain numbers must still be written
                    log.warning("%s L%d %s: switch decomposition failed (%s: %s)", cell.task, cell.layer, name, type(ex).__name__, str(ex)[:120])
                    sae = None
            if Us:
                sw = {**sw, **u_stats(dx, dxh, m, Us)}
                if sae is not None and name == "all":
                    atom_cache = atom_cache or atom_stats(sae, Us)
                if atom_cache:
                    sw = {**sw, **atom_cache}
            rows_out.append({"task": cell.task, "layer": cell.layer, "dict": sid.key, "group": name, "n_pairs": len(idx),
                             "n_rows": int(m.sum()), "dx_energy_share": float((dx[m].double() ** 2).sum()) / max(1e-30, tot),
                             "gamma_rand_k": a.rank, **st, **sw})
        log.info("%s L%d %s: gamma whole %.3f (random %d-d %.3f)", cell.task, cell.layer, sid.key,
                 rows_out[-3]["gamma_whole"], a.rank, rows_out[-3]["gamma_rand_mean"])
    with (run_dir / "gain_probe.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows_out)
    (run_dir / "manifest.json").write_text(json.dumps({
        "exp_id": "PG", "run_hash": run_hash, "status": "complete", "smoke": a.smoke, "tiny": a.tiny, "table": "gain_probe.csv",
        "config": {"name": "gain_probe", "identity": ident, "source_config": a.config}, "git": git, "packages": provenance.packages(),
        "model": R.spec.key(), "created": provenance.now(), "wall_time_s": round(time.time() - t0, 1)}, indent=1, default=str))
    log.info("PG %s -> %s (%d rows)", run_hash, run_dir, len(rows_out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
