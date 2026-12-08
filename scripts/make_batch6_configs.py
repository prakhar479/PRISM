#!/usr/bin/env python
"""Generate the batch-6 configs (configs/batch6/*.yaml; docs/NEXT_BATCH6_PLAN.md). Edit this script, not the YAML.

    python scripts/make_batch6_configs.py            # write + validate
    python scripts/make_batch6_configs.py --check

Batch 6 is the LAST box (one 4-GPU job, ~12-14 h) and, after the swarm review of 2026-12-08, hardens the central claim as well as answering the two questions batch 5 left open:
  (1) ALONG THE TASK SUBSPACE the reconstructed difference is ALIGNED (cos_U 0.9-1.0) but TOO SHORT (length_U 0.3-0.8) on Gemma 2 and on Gemma 3 people-cities / IOI, and gamma_U tracks
      capture (rho 0.9). Is the deficit PURE attenuation along U? Oracle test, no new dictionary: feat_A_along_U with the U-component of the reconstructed difference scaled by
      1.25 / 1.5 / 2 / 3 (conditions feat_A_along_U_s125 ... s300). If capture returns to ~1 at some scale, it is attenuation; if it saturates below 1, it is not.
  (2) Is the information that `lin` recovers in the SUB-threshold part? Batch 5's zlin was algebraically lin (z is affine in x), and thr<p> decodes hundreds of latents (CE +7 nats at L13).
      The clean contrast is clin (active codes) vs slin (only the positive sub-threshold pre-activations z 1[0 < z <= thr]).
P60 / P61 (Gemma 3 / Gemma 2): oracle-scaled along-U write-back, three direction estimators (rank-8 DAS x3 seeds, rank-1 DAS, rank-1 difference of means); plain dictionaries only.
P62 / P63 (Gemma 3 / Gemma 2): lin and its controls in one run: rlin, plin (decoupled x), linr<k> (rank curve), slin (sub-threshold)."""
import argparse
import sys

import yaml

import _bootstrap  # noqa: F401
import make_batch2_configs as B2
import make_batch3_configs as B3
import make_batch5_configs as B5
from harness.profile import REPO_ROOT

OUT = REPO_ROOT / "configs" / "batch6"
SCALED = ["feat_A_along_U_s125", "feat_A_along_U_s150", "feat_A_along_U_s200", "feat_A_along_U_s300"]
CONDS = ["feat_A_along_U", "full_along_U", *SCALED]


LAYERS_SCALE_G3 = [9, 11, 13, 15, 17, 22]
LAYERS_CTRL_G3 = [13, 15, 17]
LAYERS_CTRL_G2 = [12, 18]
CONTROLS = ["lin", "rlin", "plin", "linr4", "linr16", "linr64", "linr256", "slin"]
ESTIMATORS = [*B2.DAS3, "das1v2_kl_s0", "diffmean"]                      # the second, non-DAS direction estimator (rank-1 difference of means) for robustness


def configs() -> dict:
    out = {}
    dirs = B2.directions(ESTIMATORS, ranks=(1, 8), r_max=8, conds=CONDS)
    cells = [B2.cell(t, L, B3.d3(L)) for L in LAYERS_SCALE_G3 for t in B3.TASKS3]
    out["P60"] = B2.base("P60", "attenuation_oracle_gemma3",
                         "Pure attenuation along the task subspace? Gemma 3 1B, small L0, plain dictionaries, layers 9-22 x people-cities / object tracking / IOI: capture with the U-component of the "
                         "reconstructed difference scaled by 1.25 / 1.5 / 2 / 3 (oracle: no new dictionary), for the rank-8 DAS subspace (3 seeds) AND two non-DAS-fit directions "
                         "(rank-1 DAS, rank-1 difference of means) to test that capture and the scaling result do not depend on the estimator.",
                         B3.G3_PS, model="gemma-3-1b-pt", cells=cells, generic=B2.G3_GENERIC, conditions=B5.BASE_CONDS, directions=dirs)
    cells = [B2.cell(t, L, B2.g2(L)) for L in B5.LAYERS_G2 for t in B5.TASKS_G2]
    out["P61"] = B2.base("P61", "attenuation_oracle_gemma2",
                         "P60 on Gemma 2 2B (16k): running sum / people-cities / object tracking at layers 6 / 12 / 18 / 24.",
                         B2.G2_PS, cells=cells, generic=B2.G2_GENERIC, conditions=B5.BASE_CONDS, directions=dirs)
    cells = [c for L in LAYERS_CTRL_G3 for t in B3.TASKS3 for c in B5.with_ladder(t, L, B3.d3(L), CONTROLS)]
    out["P62"] = B2.base("P62", "lin_controls_gemma3",
                         "Hardening the central claim (lin repairs because x holds the information): on the SAME cells, in the SAME run as lin, the controls the reviewers asked for. rlin = random map of lin's norm; "
                         "plin = lin's map applied to the x of a DIFFERENT row (same marginal, decoupled from this token); linr4 / 16 / 64 / 256 = lin truncated to rank k (how many dimensions does the repair need?); "
                         "slin = ridge on the sub-threshold positive pre-activations only. Gemma 3 1B, small L0, layers 13 / 15 / 17 x 3 tasks.",
                         B3.G3_PS, model="gemma-3-1b-pt", cells=cells, generic=B2.G3_GENERIC, conditions=B5.BASE_CONDS, directions=B2.directions(B2.DAS3))
    cells = [c for L in LAYERS_CTRL_G2 for t in B5.TASKS_G2 for c in B5.with_ladder(t, L, B2.g2(L), CONTROLS)]
    out["P63"] = B2.base("P63", "lin_controls_gemma2",
                         "P62 on Gemma 2 2B (16k) at layers 12 / 18: running sum / people-cities / object tracking.",
                         B2.G2_PS, cells=cells, generic=B2.G2_GENERIC, conditions=B5.BASE_CONDS, directions=B2.directions(B2.DAS3))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    bad = []
    for k, d in configs().items():
        text = "# GENERATED by scripts/make_batch6_configs.py: edit the script, not this file\n" + yaml.safe_dump(d, sort_keys=False, width=140)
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
