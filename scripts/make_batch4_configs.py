#!/usr/bin/env python
"""Generate the batch-4 experiment configs (configs/batch4/*.yaml; docs/NEXT_BATCH4_PLAN.md). Edit this script, not the YAML.

    python scripts/make_batch4_configs.py            # write + validate
    python scripts/make_batch4_configs.py --check    # fail if a file is out of date

Batch 4 follows batch 2 (the sensitivity repair is a NO-GO: catalogue R9) and batch 3's gain-deficit programme.
Branch batch4-train (queue/pilot-x5-server.yaml): can TRAINING fix what a post-hoc add-on cannot? (catalogue O5)
  P40  Gemma 2 2B canonical cells x {Gemma Scope, KL+MSE fine-tune, MSE-only control, KL+diff, MSE+diff (lambda 1), KL+diff (lambda 3)} x {plain, gain}
Branch batch4-atlas2 (queue/pilot-x6-server.yaml): replicate batch 3's mechanism on the second model and finish the atlas
  P21  Gemma 2 2B depth atlas (rerun of batch 2's failed run: config configs/batch2/P21.yaml)
  P42  Gemma 2 gain atlas: gain / gaind add-ons + position-resolved capture at 8 layers x 3 tasks
  P43  PCA reconstruction baseline on Gemma 2 (rank 64 / 256)
  P44  placebo pairs on Gemma 2 (stages 1-2; read by gain_probe)
  P2   the breadth pilot's dictionary-family sweep (configs/pilot/P2.yaml; never completed)
Protocol (catalogue S10): DAS v2 kl, 3 independent seeds (the SAME estimator names as batches 2 / 3 so rotations are shared), random nulls."""
import argparse
import sys

import yaml

import _bootstrap  # noqa: F401
import make_batch2_configs as B2
import make_batch3_configs as B3
import make_pilot_configs as MP
from harness.profile import REPO_ROOT

OUT = REPO_ROOT / "configs" / "batch4"
TRAIN_LAYERS = (12, 18, 24)
CELLS_TRAIN = [("add_chain", 18), ("people_cities", 12), ("people_cities", 18), ("people_cities", 24), ("entity_track", 12), ("entity_track", 18)]
# trained-dictionary prefixes of P40 (scripts/train_dictionary.py flags in queue/pilot-x5-server.yaml): name -> what it is
TRAINED = {"klft": "KL+MSE fine-tune (the published recipe)", "mseft": "MSE-only fine-tune, same schedule (control)",
           "klftd1": "KL+MSE + difference loss, lambda 1", "mseftd1": "MSE + difference loss, lambda 1", "klftd3": "KL+MSE + difference loss, lambda 3", "klftd10": "KL+MSE + difference loss, lambda 10",
           "klftr": "KL+MSE, independent training seed (noise floor of the training itself)", "klftd3r": "KL+MSE + difference loss lambda 3, independent training seed"}
LAYERS_G2 = [6, 10, 12, 14, 16, 18, 20, 22]
TASKS_G2 = ("add_chain", "people_cities", "entity_track")
LAYERS_PLC = [6, 10, 12, 14, 18, 22]
LAYERS_PCA2 = [6, 12, 18, 22]
BASE_CONDS = ["feat_A_errB", "feat_A_meanPos", "feat_B_errA"]


def configs() -> dict:
    out = {}
    # ======================================================================= branch batch4-train
    cells = []
    for task, L in CELLS_TRAIN:
        sae = B2.g2(L)
        dicts = [dict(sae)] + [{"dict": f"trained:{p}_L{L}_16k", "width": "16k"} for p in TRAINED]
        for dd in dicts:
            cells += [B2.cell(task, L, dict(dd)), B2.cell(task, L, {**dd, "addon": "gain"})]
        cells += [B2.cell(task, L, {**sae, "addon": "dgain"}), B2.cell(task, L, {**sae, "addon": "mgain"})]      # structure of the post-hoc correction, Gemma Scope only
    out["P40"] = B2.base("P40", "training_vs_posthoc_gemma2",
                         "Can TRAINING fix what post-hoc add-ons cannot? Gemma 2 2B, 16k, layers 12 / 18 / 24: the Gemma Scope SAE, its KL+MSE fine-tune, the MSE-only "
                         "control (same schedule: is the KL doing anything beyond extra training?), and four fine-tunes with a DIFFERENCE loss (lambda 1 / 3 / 10, and MSE + difference) (relative error of "
                         "x_hat(t) - x_hat(t') on one-token-substitution pairs of generic text; no task labels), each with and without the scalar gain. "
                         "Capture and feature-only gap of the DAS subspace, held-out CE / FVU in PF. " + "; ".join(f"{k}: {v}" for k, v in TRAINED.items()),
                         B2.G2_PS, cells=cells, generic=B2.G2_GENERIC, conditions=BASE_CONDS, directions=B2.directions(B2.DAS3))
    # ======================================================================= branch batch4-atlas2
    cells = []
    for L in LAYERS_G2:
        for task in TASKS_G2:
            sae = B2.g2(L)
            cells += [B2.cell(task, L, dict(sae)), B2.cell(task, L, {**sae, "addon": "gain"}), B2.cell(task, L, {**sae, "addon": "gaind"})]
            if L in (12, 18):
                cells += [B2.cell(task, L, {**sae, "addon": "dgain"}), B2.cell(task, L, {**sae, "addon": "mgain"})]
    out["P42"] = B2.base("P42", "gain_atlas_gemma2",
                         "Batch 3's gain programme on Gemma 2 2B (16k): does one label-free scalar (gain, gaind) restore capture, and is capture of the final-token row "
                         "different from the context rows? 8 layers x running sum / people-cities / object tracking; position-resolved conditions on every cell.",
                         B2.G2_PS, cells=cells, generic=B2.G2_GENERIC, conditions=BASE_CONDS,
                         directions=B2.directions(B2.DAS3, conds=B3.POS_CONDS))
    cells = [B2.cell(t, L, {"dict": f"trained:pca_g2_L{L}_r{r}", "width": "16k"}) for L in LAYERS_PCA2 for r in (64, 256) for t in TASKS_G2]
    out["P43"] = B2.base("P43", "pca_baseline_gemma2",
                         "The dictionary-independent baseline on Gemma 2 2B: rank-64 / rank-256 PCA reconstruction at layers 6 / 12 / 18 / 22 (P33's counterpart).",
                         B2.G2_PS, cells=cells, conditions=BASE_CONDS, directions=B2.directions(B2.DAS3))
    cells = [MP.pc(L, B2.g2(L), "pc_en_placebo") for L in LAYERS_PLC]
    out["P44"] = B2.base("P44", "placebo_pairs_gemma2",
                         "PLACEBO minimal pairs on Gemma 2 2B (people-cities: another person's city changes, the answer does not). Stages 1 and 2 only; "
                         "scripts/gain_probe.py --all-test reads the cached spans and reconstructions. Never fitted, never patched.",
                         {"people_cities": "prompt_sets/people_cities_placebo.jsonl.gz"}, cells=cells, conditions=["feat_A_errB"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    bad = []
    for k, d in configs().items():
        text = "# GENERATED by scripts/make_batch4_configs.py: edit the script, not this file\n" + yaml.safe_dump(d, sort_keys=False, width=140)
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
