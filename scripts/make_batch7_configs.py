#!/usr/bin/env python
"""Generate the batch-7 configs (configs/batch7/*.yaml; docs/NEXT_BATCH7_PLAN.md). Edit this script, not the YAML.

    python scripts/make_batch7_configs.py            # write + validate
    python scripts/make_batch7_configs.py --check

Batch 7 = the CONTROLS box the research-team review asked for (one 4-GPU job). Same cells, pairs and subspaces as P62 / P63, so every contrast is within-cell:
  iso    scalar re-insertion of x (alpha = scalar ridge of eps on x): is lin more than an isotropic un-shrink?  (isot = tr(W_lin)/d variant)
  mslin  ridge on the MIRROR band z in [-theta, 0);  nrslin / fslin = ridge on the NEAR (theta/2, theta] / FAR (0, theta/2] halves of the sub-threshold band: is it the dead zone or capacity?
  full_along_U_s<p>  the TRUE write-back x_B + p P_U(x_A - x_B), p = 25..300 %: how does the behaviour respond to a SHORTER / LONGER along-U step (the correct attenuation test: compare with feat_A_along_U_s<p>)
  feat_A_tit_s<p>  MAGNITUDE TITRATION: x_B + (p/100)(x_A - x_B) through the SAE, p = 25..1000, vs full_along_U_s<p> (P64-P67; P66/P67 = every atlas layer, the clean layers are the negative control)
  hslin / h2slin  slin restricted to a random half of the latents / its complement (capacity control with the same band)
  threshold_stats.py (CPU): per-layer sub-threshold density, mass, energy, jump size; gain_probe: + energy share of the difference in U."""
import argparse
import sys

import yaml

import _bootstrap  # noqa: F401
import make_batch2_configs as B2
import make_batch3_configs as B3
import make_batch5_configs as B5
import make_batch6_configs as B6
from harness.conditions import FULL_SCALED_CONDITIONS, TIT_CONDITIONS
from harness.profile import REPO_ROOT

OUT = REPO_ROOT / "configs" / "batch7"
CONDS = ["feat_A_along_U", "full_along_U", *B6.SCALED, *FULL_SCALED_CONDITIONS, *TIT_CONDITIONS]
CONTROLS = ["lin", "slin", "iso", "isot", "mslin", "nrslin", "fslin", "hslin", "h2slin"]


def configs() -> dict:
    out = {}
    dirs = B2.directions(B2.DAS3, conds=CONDS)
    cells = [c for L in B6.LAYERS_CTRL_G3 for t in B3.TASKS3 for c in B5.with_ladder(t, L, B3.d3(L), CONTROLS)]
    out["P64"] = B2.base("P64", "iso_band_controls_gemma3",
                         "Controls for the add-on ladder, Gemma 3 1B small L0, layers 13/15/17 x 3 tasks, same cells as P62: iso / isot (isotropic re-insertion of x), mslin (mirror band z in [-theta,0)), "
                         "nrslin / fslin (near / far halves of the sub-threshold band), against lin and slin; plus the TRUE write-back scaled to 25..300 % along U (full_along_U_s<p>) next to the features-only scaled one.",
                         B3.G3_PS, model="gemma-3-1b-pt", cells=cells, generic=B2.G3_GENERIC, conditions=B5.BASE_CONDS, directions=dirs)
    cells = [c for L in B6.LAYERS_CTRL_G2 for t in B5.TASKS_G2 for c in B5.with_ladder(t, L, B2.g2(L), CONTROLS)]
    out["P65"] = B2.base("P65", "iso_band_controls_gemma2",
                         "P64 on Gemma 2 2B (16k) at layers 12 / 18: running sum / people-cities / object tracking.",
                         B2.G2_PS, cells=cells, generic=B2.G2_GENERIC, conditions=B5.BASE_CONDS, directions=dirs)
    # redundancy: the titration (and the scaled true write-back) on EVERY layer of the atlas, plain dictionaries, so that the clean layers are the negative control
    cells = [B2.cell(t, L, B3.d3(L)) for L in B6.LAYERS_SCALE_G3 for t in B3.TASKS3]
    out["P66"] = B2.base("P66", "titration_gemma3",
                         "MAGNITUDE TITRATION, Gemma 3 1B small L0, layers 9-22 x 3 tasks: the residual x_B + (p/100)(x_A - x_B), p = 25..1000, goes through the SAE and its along-U part is written back "
                         "(feat_A_tit_s<p>); compare with the true write-back at the same scale (full_along_U_s<p>). Dead-zone account: capture rises with p at the dip and stays flat at clean layers.",
                         B3.G3_PS, model="gemma-3-1b-pt", cells=cells, generic=B2.G3_GENERIC, conditions=B5.BASE_CONDS, directions=dirs)
    cells = [B2.cell(t, L, B2.g2(L)) for L in B5.LAYERS_G2 for t in B5.TASKS_G2]
    out["P67"] = B2.base("P67", "titration_gemma2",
                         "P66 on Gemma 2 2B (16k): running sum / people-cities / object tracking at layers 6 / 12 / 18 / 24.",
                         B2.G2_PS, cells=cells, generic=B2.G2_GENERIC, conditions=B5.BASE_CONDS, directions=dirs)
    # label-free scale statistics on EVERY atlas layer (CPU after stage 1): threshold_stats incl. alpha_iso / alpha_isot / mirror density. One task per layer; an isot cell
    # makes stage 1 cache the generic residuals of that layer (a base-only cell does not: the clean-layer TS jobs of the first box failed on exactly that).
    cells = [c for L in range(26) for c in B5.with_ladder("people_cities", L, B3.d3(L), ["isot"])]
    out["P68"] = B2.base("P68", "scale_stats_atlas_gemma3",
                         "Label-free per-layer scale statistics (threshold_stats: l0, sub-threshold density, mirror density, alpha_iso, alpha_isot = tr(W_lin)/d) on all 26 layers of Gemma 3 1B (small L0). "
                         "Tests the candidate locator: does alpha_isot (the along-U shortfall an isotropic un-shrink removes) predict the atlas dip?",
                         {"people_cities": B3.G3_PS["people_cities"]}, model="gemma-3-1b-pt", cells=cells, generic=B2.G3_GENERIC, conditions=B5.BASE_CONDS, directions=B2.directions(B2.DAS3[:1]))
    cells = [c for L in range(2, 25, 2) for c in B5.with_ladder("people_cities", L, B2.g2(L), ["isot"])]
    out["P69"] = B2.base("P69", "scale_stats_atlas_gemma2",
                         "P68 on Gemma 2 2B (16k), layers 2, 4, ..., 24.",
                         {"people_cities": B2.G2_PS["people_cities"]}, cells=cells, generic=B2.G2_GENERIC, conditions=B5.BASE_CONDS, directions=B2.directions(B2.DAS3[:1]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    bad = []
    for k, d in configs().items():
        text = "# GENERATED by scripts/make_batch7_configs.py: edit the script, not this file\n" + yaml.safe_dump(d, sort_keys=False, width=140)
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
