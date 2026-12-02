#!/usr/bin/env python
"""Generate the batch-3 experiment configs (configs/batch3/*.yaml; docs/NEXT_BATCH3_PLAN.md). Edit this script, not the YAML.

    python scripts/make_batch3_configs.py            # write + validate
    python scripts/make_batch3_configs.py --check    # fail if a file is out of date

Batch 3 follows the batch-2 reviews (docs/FINDINGS_CATALOGUE.md A2, A3): the mid-depth capture dip is largely a GAIN deficit (the reconstruction of
a small A-B difference is too short), and "the error is less harmful than noise" was a mislabelled ratio.
Branch batch3-mechanism (queue/pilot-x3-server.yaml): why does capture dip? Run on the node that holds batch 2's caches (DAS rotations are reused).
  P30  position-resolved capture: the along-subspace write-back on the final-token row vs the context rows (Gemma 3 1B, 13 layers, small L0)
  P31  scalar-gain add-ons (gain, gaind) on the dip layers: does one label-free number restore capture? (small and big L0)
  P32  PLACEBO pairs (answer unchanged): the same cells, stages 1-2 only, read by scripts/gain_probe.py (is the deficit generic?)
  P35  the gain at the 17 layers P31 does not cover (the curve over the whole depth)
  P33  PCA reconstruction (rank 64 / 256) as a dictionary-independent baseline at the dip layers
Branch batch3-repair2 (queue/pilot-x4-server.yaml): the batch-2 repair question with the review's fixes + the noise protocol.
  P34  Gemma 3 1B repair at the dip layers: var / fis / wsens, five random draws, oracles, a k = d sanity cell, gain add-ons
  P36  Gemma 2 2B canonical cells (RS L18, PC L12, OT L12): the same design (the corrected counterpart of batch 2's P23)
  PF_* with --protocol: splice vs noise alone, dose-response, shuffled error, on Gemma 3 (all 26 layers) and Gemma 2
Protocol (catalogue S10): DAS v2 kl, 3 independent seeds (the SAME estimator names as batch 2 so rotations are shared), random nulls, held-out validity."""
import argparse
import sys

import yaml

import _bootstrap  # noqa: F401
import make_batch2_configs as B2
import make_pilot_configs as MP
from harness.profile import REPO_ROOT

OUT = REPO_ROOT / "configs" / "batch3"
LAYERS_POS = [3, 7, 9, 11, 12, 13, 14, 15, 16, 17, 18, 20, 22]         # P30, P32: the depth sweep around the dip
LAYERS_GAIN = [7, 9, 11, 13, 14, 15, 17, 20, 22]                       # P31
LAYERS_PCA = [7, 13, 15, 17, 22]
LAYERS_DGM = [11, 13, 15, 17]                                          # P31: per-dimension / matrix gain (is the deficit a scalar?)
LAYERS_ATLAS = [L for L in range(26) if L not in LAYERS_GAIN]           # P35: the gain at every OTHER layer, so the curve covers the whole depth
LAYERS_REPAIR = [7, 13, 15, 17, 22]                                    # P34: dip (13-17) and two controls
TASKS3 = ("people_cities", "entity_track", "ioi_control")
G3_PS = {k: B2.G3_PS[k] for k in TASKS3}
POS_CONDS = ["feat_A_along_U", "full_along_U", "feat_A_along_U_last", "feat_A_along_U_ctx", "full_along_U_last", "full_along_U_ctx"]
BASE_CONDS = ["feat_A_errB", "feat_A_meanPos", "feat_B_errA"]


def d3(L, l0="small"):
    return {"dict": f"gs2_1b_all_L{L}_16k_{l0}"}


def repair_addons():
    out = ["lin", "gain", "var32", "fis8", "fis32", "wsens8", "wsens32", "sens32", "owsens32", "ofis32", "ovar32"]
    out += [f"rnd32s{i}" for i in range(5)]
    out += ["ovar128", "ovar512"]                                       # batch-2 Box B: oracles at k = 32 close < 0.1, so how many dimensions does the error need?
    return out


def configs() -> dict:
    out = {}
    # ======================================================================= branch batch3-mechanism
    cells = [B2.cell(t, L, d3(L)) for L in LAYERS_POS for t in TASKS3]
    out["P30"] = B2.base("P30", "position_resolved_capture",
                         "Capture of the rank-8 DAS subspace restricted to the final-token row or to the context rows of the patched span (Gemma 3 1B, "
                         "small-L0 dictionaries, 13 layers around the dip). The mechanism review found the whole causal effect at context rows through "
                         "L16 and at the final token from L17 on; is the dip a context-row dip?",
                         G3_PS, model="gemma-3-1b-pt", cells=cells, conditions=BASE_CONDS, directions=B2.directions(B2.DAS3, conds=POS_CONDS))
    cells = []
    for L in LAYERS_GAIN:
        for t in TASKS3:
            for l0 in ("small", "big"):
                cells += [B2.cell(t, L, d3(L, l0)), B2.cell(t, L, {**d3(L, l0), "addon": "gain"}), B2.cell(t, L, {**d3(L, l0), "addon": "gaind"})]
    for L in LAYERS_DGM:                                                    # structure of the correction: scalar (gain) vs per-axis (dgain) vs d x d (mgain)
        for t in TASKS3:
            cells += [B2.cell(t, L, {**d3(L), "addon": "dgain"}), B2.cell(t, L, {**d3(L), "addon": "mgain"})]
    out["P31"] = B2.base("P31", "gain_addons_gemma3",
                         "Does ONE scalar fix the dip? x_hat' = x_hat + (g - 1)(x_hat - m): g fitted on generic text by regression of x on x_hat over "
                         "tokens (gain) or over differences of two tokens (gaind). Label-free, one number per dictionary. Capture and the feature-only "
                         "gap with and without it, 9 layers around the dip, 3 tasks, small and big L0 (Gemma 3 1B).",
                         G3_PS, model="gemma-3-1b-pt", cells=cells, generic=B2.G3_GENERIC, conditions=BASE_CONDS, directions=B2.directions(B2.DAS3))
    cells = []
    for L in LAYERS_ATLAS:
        for t in TASKS3:
            cells += [B2.cell(t, L, d3(L)), B2.cell(t, L, {**d3(L), "addon": "gain"})]
    out["P35"] = B2.base("P35", "gain_atlas_gemma3",
                         "The scalar gain at EVERY layer P31 does not cover (the other 17 of the 26 layers; small L0): with P31 the capture-with-and-without-gain "
                         "curve spans the whole depth. The gain probe (GP_P35) adds gamma and its switch / dead-zone decomposition at every layer.",
                         G3_PS, model="gemma-3-1b-pt", cells=cells, generic=B2.G3_GENERIC, conditions=BASE_CONDS, directions=B2.directions(B2.DAS3))
    cells = [{**MP.pc(L, d3(L, l0), "pc_en_placebo")} for L in LAYERS_POS for l0 in ("small", "big")]
    out["P32"] = B2.base("P32", "placebo_pairs_gemma3",
                         "PLACEBO minimal pairs (people-cities: another person's city changes, the ANSWER does not). Stages 1 and 2 only: "
                         "scripts/gain_probe.py reads the cached spans and reconstructions and reports the reconstruction's gain on these differences, to be "
                         "compared with the gain on the real pairs of P30. Never fitted, never patched.",
                         {"people_cities": "prompt_sets/people_cities_placebo_g3.jsonl.gz"}, model="gemma-3-1b-pt", cells=cells,
                         conditions=["feat_A_errB"])
    cells = []
    for L in LAYERS_PCA:
        for r in (64, 256):
            for t in TASKS3:
                cells.append(B2.cell(t, L, {"dict": f"trained:pca_g3_L{L}_r{r}", "width": "16k"}))
    out["P33"] = B2.base("P33", "pca_baseline_gemma3",
                         "A dictionary-INDEPENDENT baseline for the dip: the rank-64 / rank-256 PCA reconstruction of the residual stream (no sparsity, no "
                         "learned encoder) at the dip layers. If capture along the task subspace shows the same depth pattern at matched FVU, the pattern "
                         "belongs to the residual stream's geometry, not to sparse dictionaries.",
                         G3_PS, model="gemma-3-1b-pt", cells=cells, conditions=BASE_CONDS, directions=B2.directions(B2.DAS3))
    # ======================================================================= branch batch3-repair2
    sw = [(t, L) for L in LAYERS_REPAIR for t in ("people_cities", "entity_track")]
    out["P34"] = B2.base("P34", "repair_v2_gemma3",
                         "The batch-2 repair question with the review's fixes, on Gemma 3 1B at the dip: a k-dimensional linearly predicted piece of the SAE error "
                         "whose subspace comes from generic text only (var, fis, wsens = F^1/2 Cov F^1/2; the indefinite `sens` kept for comparison), FIVE random "
                         "draws as the null, oracle projections, a k = d (1152) sanity cell that must close the gap, and the scalar gain. People-cities and object "
                         "tracking at layers 7 / 13 / 15 / 17 / 22 (small-L0 dictionaries).",
                         G3_PS, model="gemma-3-1b-pt",
                         cells=B2.repair_cells(sw, ["small"], repair_addons() + ["ovar1152"], lambda L, w: d3(L)),
                         generic=B2.G3_GENERIC, conditions=BASE_CONDS, directions=B2.directions(B2.DAS3))
    canon = [("add_chain", 18), ("people_cities", 12), ("entity_track", 12)]
    out["P36"] = B2.base("P36", "repair_v2_gemma2",
                         "P34's design on Gemma 2 2B at the canonical cells (running sum L18, people-cities L12, object tracking L12; 16k): the corrected counterpart "
                         "of batch 2's P23, with a k = d (2304) sanity cell.",
                         B2.G2_PS, cells=B2.repair_cells(canon, ["16k"], repair_addons() + ["ovar2304"], B2.g2), generic=B2.G2_GENERIC,
                         conditions=BASE_CONDS, directions=B2.directions(B2.DAS3))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    bad = []
    for k, d in configs().items():
        text = "# GENERATED by scripts/make_batch3_configs.py: edit the script, not this file\n" + yaml.safe_dump(d, sort_keys=False, width=140)
        p = OUT / f"{k}.yaml"
        if a.check:
            if not p.exists() or p.read_text() != text:
                bad.append(p.name)
            continue
        p.write_text(text)
        from harness.config import ExpConfig
        ExpConfig.load(p)                                   # validates
        print(f"{p.relative_to(REPO_ROOT)}: {len(d['cells'])} cells")
    if bad:
        print("out of date:", bad)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
