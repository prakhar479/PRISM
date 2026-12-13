#!/usr/bin/env python
"""Generate the batch-9 configs (configs/batch9/*.yaml; queue/pilot-x13-server.yaml). Edit this script, not the YAML.

    python scripts/make_batch9_configs.py            # write + validate
    python scripts/make_batch9_configs.py --check

Batch 9 = GENERALITY + CALIBRATION, one queue (readings fixed in docs/NEXT_BATCH9_PLAN.md):
  P73  Gemma Scope JumpReLU 16k at layers 6/12/18/24, all five L0 variants x 3 tasks: is the L0 dose-response (capture rises with L0, small steps lose more) present at every depth?
  P72  the SAEBench architectures (ReLU+L1, TopK, BatchTopK, JumpReLU, Gated, Matryoshka, P-anneal) at widths 4k and 65k, layer 12: does the architecture result of P70 (16k) hold at other widths?
  P76/P77  GAIN-MATCHED ARM: the same base cells as P74/P75 with the feature-only write-back scaled by 1.25 / 1.5 / 2 / 3 (feat_A_along_U_s<p>): is there a scale s* = 1/gamma, with gamma from the
       label-free perturbation-gain probe (scripts/perturbation_gain.py) or from pair differences (gain_probe.py), at which capture is ~1?  (A separate config because conditions are per config and the lin / isot cells do not need them.)
  P74  CALIBRATION DEMO: the label-free corrections lin and isot applied to feature-only write-back (steering/patching) across step sizes p = 1/4..2 on the atlas layers (Gemma 3 x6, Gemma 2 x4),
       with capture and answer-flip agreement: does the corrected write-back reproduce the true effect at every step size?
Cells use the same conditions as P70 (natural step + titration p = 25 / 50 / 200 for the feature-only and the true write-back) and no random-subspace seeds."""
import argparse
import re
import sys

import yaml

import _bootstrap  # noqa: F401
import make_batch2_configs as B2
import make_batch3_configs as B3
import make_batch5_configs as B5
import make_batch6_configs as B6
import make_batch8_configs as B8
from harness.profile import REPO_ROOT

OUT = REPO_ROOT / "configs" / "batch9"
INV = __import__("json").loads((REPO_ROOT / "configs" / "sae_inventory.json").read_text())["inventory"]
LAYERS_G2 = B5.LAYERS_G2                                   # 6, 12, 18, 24
CONDS = ["feat_A_along_U", "full_along_U", *B8.TIT]
CORR = ["lin", "isot"]


def suite(width):
    """SAEBench dictionaries of the given width at layer 12 (registry), sorted by architecture then sparsity."""
    reg = yaml.safe_load(B8.REG.read_text())["dictionaries"]
    out = []
    for name, d in reg.items():
        if name.startswith("sb_") and d.get("layer") == 12 and d.get("width") == width:
            m = re.match(rf"sb_(.+?)_{width}_L12_", name)
            out.append((m.group(1), d.get("l0") or 0, name))
    order = {a: i for i, a in enumerate(B8.ARCH)}
    return sorted(out, key=lambda t: (order[t[0]], t[1], t[2]))


def configs() -> dict:
    out = {}
    dirs = B2.directions(B2.DAS3, conds=CONDS, seeds=0)
    cells = []
    for L in LAYERS_G2:
        for l0 in INV[str(L)]["16k"]:
            for t in B5.TASKS_G2:
                cells.append(B2.cell(t, L, {"width": "16k", "l0": l0, "rule": "explicit"}))
    out["P73"] = B2.base("P73", "l0_dose_response_gemma2",
                         "Gemma Scope JumpReLU 16k at layers 6 / 12 / 18 / 24, every released L0 variant, 3 tasks: capture and the step-size titration (p = 25 / 50 / 100 / 200) against L0 at four depths.",
                         B2.G2_PS, cells=cells, generic=B2.G2_GENERIC, conditions=B5.BASE_CONDS, directions=dirs)
    cells = []
    for w in ("4k", "65k"):
        ds = suite(w)
        assert {a for a, _, _ in ds} == set(B8.ARCH), (w, sorted({a for a, _, _ in ds}))
        cells += [B2.cell(t, 12, {"dict": n}) for _, _, n in ds for t in B5.TASKS_G2]
    out["P72"] = B2.base("P72", "architecture_widths_gemma2",
                         "P70 at widths 4k and 65k: the SAEBench architectures (one recipe per width) at Gemma 2 2B layer 12, natural step and titration, 3 tasks, same DAS subspaces.",
                         B2.G2_PS, cells=cells, generic=B2.G2_GENERIC, conditions=B5.BASE_CONDS, directions=dirs)
    g3 = [c for L in B6.LAYERS_SCALE_G3 for t in B3.TASKS3 for c in B5.with_ladder(t, L, B3.d3(L), CORR)]
    g2 = [c for L in LAYERS_G2 for t in B5.TASKS_G2 for c in B5.with_ladder(t, L, B2.g2(L), CORR)]
    out["P74"] = B2.base("P74", "calibration_demo",
                         "Calibration demo: feature-only write-back with the label-free corrections lin / isot at step sizes p = 25 / 50 / 100 / 200 and the true write-back at the same sizes, on the atlas layers "
                         "(Gemma 3 1B small L0 x 6 layers x 3 tasks; Gemma 2 2B 16k x 4 layers x 3 tasks): capture and answer-flip agreement with and without the correction.",
                         {**B3.G3_PS, **B2.G2_PS}, model="gemma-3-1b-pt", cells=g3, generic=B2.G3_GENERIC, conditions=B5.BASE_CONDS, directions=dirs)
    out["P75"] = B2.base("P75", "calibration_demo_gemma2",
                         "P74 on Gemma 2 2B (16k): running sum / people-cities / object tracking at layers 6 / 12 / 18 / 24.",
                         B2.G2_PS, cells=g2, generic=B2.G2_GENERIC, conditions=B5.BASE_CONDS, directions=dirs)
    out["P74"]["prompt_sets"] = dict(B3.G3_PS)
    gdirs = B2.directions(B2.DAS3, conds=[*CONDS, *B6.SCALED], seeds=0)
    out["P76"] = B2.base("P76", "gain_matched_gemma3",
                         "Gain-matched arm, Gemma 3 1B small L0, 6 layers x 3 tasks (the base cells of P74): the feature-only write-back scaled by 1.25 / 1.5 / 2 / 3 next to the natural step and the titration; "
                         "tests capture at the label-free scale 1/gamma.",
                         dict(B3.G3_PS), model="gemma-3-1b-pt", cells=[B2.cell(t, L, B3.d3(L)) for L in B6.LAYERS_SCALE_G3 for t in B3.TASKS3], generic=B2.G3_GENERIC,
                         conditions=B5.BASE_CONDS, directions=gdirs)
    out["P77"] = B2.base("P77", "gain_matched_gemma2",
                         "P76 on Gemma 2 2B (16k), layers 6 / 12 / 18 / 24 x 3 tasks.",
                         B2.G2_PS, cells=[B2.cell(t, L, B2.g2(L)) for L in LAYERS_G2 for t in B5.TASKS_G2], generic=B2.G2_GENERIC, conditions=B5.BASE_CONDS, directions=gdirs)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    bad = []
    for k, d in configs().items():
        text = "# GENERATED by scripts/make_batch9_configs.py: edit the script, not this file\n" + yaml.safe_dump(d, sort_keys=False, width=140)
        p = OUT / f"{k}.yaml"
        if a.check:
            if not p.exists() or p.read_text() != text:
                bad.append(p.name)
            continue
        p.write_text(text)
        print("wrote", p.relative_to(REPO_ROOT), f"({len(d['cells'])} cells)")
    if bad:
        print("stale:", bad)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
