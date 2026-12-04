#!/usr/bin/env python
"""Generate the batch-5 experiment configs (configs/batch5/*.yaml; docs/NEXT_BATCH5_PLAN.md). Edit this script, not the YAML.

    python scripts/make_batch5_configs.py            # write + validate
    python scripts/make_batch5_configs.py --check    # fail if a file is out of date

Batch 5 asks ONE question, built from batches 2-4: the part of the causal subspace that a sparse dictionary loses (the 'dark matter') -- is it INFORMATION
(present in x, absent from what the dictionary keeps) or CALIBRATION (a function of the reconstruction repairs it)? What we know: a full-rank linear map of x
closes 50-100 % of the gap (P34 / P36 `lin`), maps of the active codes / of the reconstruction close ~0 (`clin`, `cmlp`, `gain`, `dgain`, `mgain`), rank <= 32 subspaces
close < 0.1, and the reconstructed difference has the right LENGTH but a poor DIRECTION (cos 0.55-0.7 at mid depth). The ladder, one rung per hypothesis:
   lin    ridge of the error on x                    (information in x)          clin   ... on the ACTIVE codes (what the dictionary keeps)
   rlin   a random map of lin's norm (null)         linxh  ... on the reconstruction x_hat            (calibration)               zlin   ... on the dense PRE-activations incl. sub-threshold ones
   thr<p> decode with thresholds scaled to p %       (thr0 = ReLU; nothing fitted: is the information just below the thresholds?)
Branch batch5-info-g3 (queue/pilot-x7-server.yaml): P50 Gemma 3 1B (212 cells with P53), P53 refusal (Gemma 3 1B-IT).
Branch batch5-info-g2 (queue/pilot-x8-server.yaml): P51 Gemma 2 2B, P52 Gemma 3 big L0, P54 Gemma 2 65k (174 cells).
Protocol (catalogue S10): DAS v2 kl, 3 independent seeds, random nulls, held-out validity; the same estimator names as batches 2-4 so rotations are shared."""
import argparse
import sys

import yaml

import _bootstrap  # noqa: F401
import make_batch2_configs as B2
import make_batch3_configs as B3
from harness.profile import REPO_ROOT

OUT = REPO_ROOT / "configs" / "batch5"
LADDER = ["lin", "rlin", "linxh", "zlin", "clin", "thr0", "thr50", "thr75"]
LAYERS_G3 = [7, 9, 11, 13, 15, 17, 20, 22]
LAYERS_G2 = [6, 12, 18, 24]
LAYERS_BIG = [11, 13, 15, 17]
LAYERS_IT = [7, 12, 16, 22]
BASE_CONDS = ["feat_A_errB", "feat_A_meanPos", "feat_B_errA"]
TASKS_G2 = ("add_chain", "people_cities", "entity_track")


def with_ladder(task, layer, sae, addons):
    return [B2.cell(task, layer, dict(sae))] + [B2.cell(task, layer, {**sae, "addon": a}) for a in addons]


def configs() -> dict:
    out = {}
    # ======================================================================= branch batch5-info-g3
    cells = [c for L in LAYERS_G3 for t in B3.TASKS3 for c in with_ladder(t, L, B3.d3(L), LADDER)]
    out["P50"] = B2.base("P50", "information_ladder_gemma3",
                         "Information or calibration? Gemma 3 1B, small L0, layers 7-22, people-cities / object tracking / IOI: capture and the feature-only gap of the rank-8 DAS subspace "
                         "with each rung of the ladder: lin (ridge on x), rlin (random map of lin's size: the null), linxh (on the reconstruction), clin (on the active codes), zlin (on all pre-activations), thr0 / thr50 / thr75 "
                         "(thresholds scaled to 0 / 50 / 75 %). Pre-set verdicts X / Z / C / none per cell (scripts/make_repair.py ladder).",
                         B3.G3_PS, model="gemma-3-1b-pt", cells=cells, generic=B2.G3_GENERIC, conditions=BASE_CONDS, directions=B2.directions(B2.DAS3))
    cells = [c for L in LAYERS_IT for c in with_ladder("refusal", L, {"dict": f"gs2_1bit_all_L{L}_16k_small"}, ["lin", "rlin", "linxh", "zlin", "clin", "thr50"])]
    out["P53"] = B2.base("P53", "information_ladder_refusal",
                         "The ladder on the refusal direction (Gemma 3 1B-IT, harmful vs harmless chat pairs, layers 7 / 12 / 16 / 22, small L0, DAS rank 1): is the safety variable's "
                         "dark part also information in x?",
                         {"refusal": B2.G3_PS["refusal"]}, model="gemma-3-1b-it", cells=cells, generic=B2.G3_GENERIC, conditions=BASE_CONDS,
                         directions=B2.directions(["das1v2_kl_s0", "das1v2_kl_s1"], ranks=(1,), r_max=1))
    # ======================================================================= branch batch5-info-g2
    cells = [c for L in LAYERS_G2 for t in TASKS_G2 for c in with_ladder(t, L, B2.g2(L), LADDER)]
    out["P51"] = B2.base("P51", "information_ladder_gemma2",
                         "The ladder on Gemma 2 2B (16k, canonical L0): running sum / people-cities / object tracking at layers 6 / 12 / 18 / 24.",
                         B2.G2_PS, cells=cells, generic=B2.G2_GENERIC, conditions=BASE_CONDS, directions=B2.directions(B2.DAS3))
    cells = [c for L in LAYERS_BIG for t in B3.TASKS3 for c in with_ladder(t, L, B3.d3(L, "big"), ["lin", "rlin", "linxh", "zlin", "clin", "thr50"])]
    out["P52"] = B2.base("P52", "information_ladder_dense_gemma3",
                         "Does the ladder's verdict survive a DENSER dictionary? Gemma 3 1B big L0 (L0 ~ 120; layers 11 / 13 / 15 / 17): lin, linxh, clin, zlin, thr50.",
                         B3.G3_PS, model="gemma-3-1b-pt", cells=cells, generic=B2.G3_GENERIC, conditions=BASE_CONDS, directions=B2.directions(B2.DAS3))
    cells = []                                                # 65k: clin / zlin would need a 65k x 65k Gram matrix (34 GB in float64): lin / linxh / thr only
    for L in (12, 18):
        for t in TASKS_G2:
            cells += with_ladder(t, L, B2.g2(L, "65k"), ["lin", "rlin", "linxh", "thr50"])
    out["P54"] = B2.base("P54", "information_ladder_wide_gemma2",
                         "Does the ladder's verdict survive a WIDER dictionary? Gemma 2 2B 65k (layers 12 / 18): lin, linxh, thr50 (the Gram matrices of clin / zlin do not fit at 65k).",
                         B2.G2_PS, cells=cells, generic=B2.G2_GENERIC, conditions=BASE_CONDS, directions=B2.directions(B2.DAS3))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    bad = []
    for k, d in configs().items():
        text = "# GENERATED by scripts/make_batch5_configs.py: edit the script, not this file\n" + yaml.safe_dump(d, sort_keys=False, width=140)
        p = OUT / f"{k}.yaml"
        if a.check:
            if not p.exists() or p.read_text() != text:
                bad.append(p.name)
            continue
        p.write_text(text)
        from harness.config import ExpConfig
        ExpConfig.load(p)
        print(f"{p.relative_to(REPO_ROOT)}: {len(d['cells'])} cells")
    if bad:
        print("out of date:", bad)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
