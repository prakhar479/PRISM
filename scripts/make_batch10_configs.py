#!/usr/bin/env python
"""Generate the batch-10 configs (configs/batch10/*.yaml; queue/pilot-x14-server.yaml). Edit this script, not the YAML.

    python scripts/make_batch10_configs.py            # write + validate
    python scripts/make_batch10_configs.py --check

Batch 10 = eight additions that harden the paper's claims (readings fixed in docs/NEXT_BATCH10_PLAN.md):
  P78/P79  SPLICED SETTING: the dictionary stays in the forward pass (feat_B_zero / feat_A_zero = the full reconstruction replaces x), with the pair difference written along U
           (feat_A_along_U_splice): capture measured on top of the SAE-in-the-loop baseline. Gemma 3 1B x6 layers x3 tasks / Gemma 2 2B x4 layers x3 tasks.
  P80/P81  STEERING DEMO: true steering vector (steer_x<c>) vs the same vector written through the dictionary (feat_steer_x<c>) with and without the label-free corrections; flip rates, logit shift, dose needed.
  P82/P83  NATURAL TASKS: country_capital (factual recall) and number_agreement (grammar), base cells + titration + corrections (needs scripts/build_natural_sets.py first).
  P84      TRAINING-SEED VARIABILITY: TopK SAEs trained from scratch (3 seeds x k 40 / 80, scripts/train_topk_seeds.py) next to the suite's TopK at Gemma 2 layer 12.
  P85      SKIP BASELINE: a dictionary fine-tuned WITH an affine skip (train_dictionary.py --mode skipft) vs the plain KL fine-tune and Gemma Scope, Gemma 2 layers 12 / 18.
  P86/P87  LARGER MODEL: Gemma 3 4B (Gemma Scope 2) 16k small / big at layers 13 / 17 / 22; and the released seed replicate of the 262k medium dictionary at layers 9 / 17 / 22.
  P88/P89  TRAINED STEERING (queue pilot-x15-server): the direction inside U that moves the answer is TRAINED on the train pairs (opt_steer_x<c>, harness/model/steer_fit.py) and compared with the mean-difference
           vector of P80/P81 in the same run, directly and through the dictionary (feat_opt_steer_x<c>), base dictionary and with the label-free corrections. Gemma 3 1B / Gemma 2 2B, same cells as P80 / P81.
  (the along-U dilution test, scripts/stein_along_u.py, runs on the cached rotations of P78 / P79.)"""
import argparse
import sys

import yaml

import _bootstrap  # noqa: F401
import make_batch2_configs as B2
import make_batch3_configs as B3
import make_batch5_configs as B5
import make_batch6_configs as B6
import make_batch8_configs as B8
import make_batch9_configs as B9
from harness.profile import REPO_ROOT

OUT = REPO_ROOT / "configs" / "batch10"
LAYERS_G2 = B5.LAYERS_G2                                    # 6, 12, 18, 24
LAYERS_G3 = B6.LAYERS_SCALE_G3                              # 9, 11, 13, 15, 17, 22
STEER_G3 = [11, 15, 22]
STEER_G2 = [12, 18]
NAT_G2 = [6, 12, 18, 24]
NAT_G3 = [9, 13, 17, 22]
L4B = [13, 17, 22]
L4B_SEED = [9, 17, 22]
SKIP_LAYERS = [12, 18]
TOPK_K = (40, 80)
TOPK_SEEDS = (0, 1, 2)
SCALES = (0.25, 0.5, 1, 2, 4)
CORR = ["lin", "isot"]
NAT_TASKS = ("country_capital", "number_agreement")
G4_REV = "cc012e0a6d0787b4adcc0fa2c4da74402494554d"
SPLICE_NON_U = [*B5.BASE_CONDS, "feat_A_zero", "feat_B_zero", "full_A", "clean_B"]
SPLICE_U = ["feat_A_along_U", "full_along_U", "feat_A_along_U_splice", *B8.TIT]
STEER_U = [f"steer_x{c:g}" for c in SCALES] + [f"feat_steer_x{c:g}" for c in SCALES]
OPT_U = [f"opt_steer_x{c:g}" for c in SCALES] + [f"feat_opt_steer_x{c:g}" for c in SCALES]


def nat_ps(g3: bool):
    return {t: f"prompt_sets/natural_{t}{'_g3' if g3 else ''}.jsonl.gz" for t in NAT_TASKS}


def topk_names():
    return [f"trained:topkscr_s{s}_k{k}_L12_16k" for k in TOPK_K for s in TOPK_SEEDS]


def configs() -> dict:
    out = {}
    sd = B2.directions(B2.DAS3, conds=SPLICE_U, seeds=0)
    out["P78"] = B2.base("P78", "spliced_gemma3", "Spliced setting, Gemma 3 1B small L0, 6 layers x 3 tasks: the dictionary's full reconstruction replaces the residual (x_hat_B baseline) and the pair difference is "
                         "written along U on top of it; capture relative to the true write-back, next to the natural-step and titration conditions.",
                         dict(B3.G3_PS), model="gemma-3-1b-pt", cells=[B2.cell(t, L, B3.d3(L)) for L in LAYERS_G3 for t in B3.TASKS3],
                         generic=B2.G3_GENERIC, conditions=SPLICE_NON_U, directions=sd)
    out["P79"] = B2.base("P79", "spliced_gemma2", "P78 on Gemma 2 2B (16k), layers 6 / 12 / 18 / 24 x 3 tasks.", B2.G2_PS,
                         cells=[B2.cell(t, L, B2.g2(L)) for L in LAYERS_G2 for t in B5.TASKS_G2], generic=B2.G2_GENERIC, conditions=SPLICE_NON_U, directions=sd)
    stdirs = B2.directions(B2.DAS3, conds=STEER_U, seeds=0)
    out["P80"] = B2.base("P80", "steering_demo_gemma3", "Steering demo, Gemma 3 1B: a norm-matched steering vector along the task subspace written directly (steer_x<c>) or through the dictionary "
                         "(feat_steer_x<c>, c = 1/4 .. 4), base dictionary and with the label-free corrections; flip rate and logit shift per dose.",
                         dict(B3.G3_PS), model="gemma-3-1b-pt", cells=[c for L in STEER_G3 for t in B3.TASKS3 for c in B5.with_ladder(t, L, B3.d3(L), CORR)],
                         generic=B2.G3_GENERIC, conditions=B5.BASE_CONDS, directions=stdirs)
    out["P81"] = B2.base("P81", "steering_demo_gemma2", "P80 on Gemma 2 2B (16k), layers 12 / 18.", B2.G2_PS,
                         cells=[c for L in STEER_G2 for t in B5.TASKS_G2 for c in B5.with_ladder(t, L, B2.g2(L), CORR)], generic=B2.G2_GENERIC, conditions=B5.BASE_CONDS, directions=stdirs)
    od = B2.directions(B2.DAS3, conds=[*STEER_U, *OPT_U], seeds=0)
    out["P88"] = B2.base("P88", "trained_steering_gemma3", "Trained steering vector, Gemma 3 1B: the direction in U that moves the answer is fitted on the train pairs (opt_steer_x<c>) and compared, in the same run, with the "
                         "mean-difference vector (steer_x<c>), directly and through the dictionary (feat_*), base dictionary and with the label-free corrections.",
                         dict(B3.G3_PS), model="gemma-3-1b-pt", cells=[c for L in STEER_G3 for t in B3.TASKS3 for c in B5.with_ladder(t, L, B3.d3(L), CORR)],
                         generic=B2.G3_GENERIC, conditions=B5.BASE_CONDS, directions=od)
    out["P89"] = B2.base("P89", "trained_steering_gemma2", "P88 on Gemma 2 2B (16k), layers 12 / 18.", B2.G2_PS,
                         cells=[c for L in STEER_G2 for t in B5.TASKS_G2 for c in B5.with_ladder(t, L, B2.g2(L), CORR)], generic=B2.G2_GENERIC, conditions=B5.BASE_CONDS, directions=od)
    nd = B2.directions(B2.DAS3, conds=["feat_A_along_U", "full_along_U", *B8.TIT], seeds=0)
    out["P82"] = B2.base("P82", "natural_tasks_gemma2", "Natural-language tasks (factual recall, subject-verb agreement), Gemma 2 2B 16k, 4 layers: natural step, titration, corrections.",
                         nat_ps(False), cells=[c for L in NAT_G2 for t in NAT_TASKS for c in B5.with_ladder(t, L, B2.g2(L), CORR)], generic=B2.G2_GENERIC,
                         conditions=B5.BASE_CONDS, directions=nd)
    out["P83"] = B2.base("P83", "natural_tasks_gemma3", "P82 on Gemma 3 1B small L0 at layers 9 / 13 / 17 / 22.", nat_ps(True), model="gemma-3-1b-pt",
                         cells=[c for L in NAT_G3 for t in NAT_TASKS for c in B5.with_ladder(t, L, B3.d3(L), CORR)], generic=B2.G3_GENERIC, conditions=B5.BASE_CONDS, directions=nd)
    td = B2.directions(B2.DAS3, conds=["feat_A_along_U", "full_along_U", *B8.TIT], seeds=0)
    topk_suite = [n for a, _, n in B9.suite("16k") if a == "topk"]
    out["P84"] = B2.base("P84", "training_seeds_topk", "Training-seed variability: TopK SAEs trained from scratch (seeds 0-2, k = 40 / 80, 16k) next to the suite's TopK, Gemma 2 layer 12, 3 tasks; "
                         "spread of capture between independently trained dictionaries of one recipe.", B2.G2_PS,
                         cells=[B2.cell(t, 12, {"dict": n, "width": "16k"}) for n in topk_names() for t in B5.TASKS_G2] + [B2.cell(t, 12, {"dict": n}) for n in topk_suite for t in B5.TASKS_G2],
                         generic=B2.G2_GENERIC, conditions=B5.BASE_CONDS, directions=td)
    sc = []
    for L in SKIP_LAYERS:
        for t in B5.TASKS_G2:
            sc += [B2.cell(t, L, B2.g2(L)), B2.cell(t, L, {"dict": f"trained:klft_L{L}_16k", "width": "16k"}), B2.cell(t, L, {"dict": f"trained:skipft_L{L}_16k", "width": "16k"})]
    out["P85"] = B2.base("P85", "skip_baseline_gemma2", "Skip baseline: a dictionary fine-tuned WITH a trained affine skip (skipft) vs the plain KL fine-tune (klft) and Gemma Scope, Gemma 2 layers 12 / 18, 3 tasks.",
                         B2.G2_PS, cells=sc, generic=B2.G2_GENERIC, conditions=B5.BASE_CONDS, directions=td)
    g4 = lambda L, l0: {"dict": f"gs2_4b_all_L{L}_16k_{l0}"}
    out["P86"] = B2.base("P86", "larger_model_gemma3_4b", "Larger model: Gemma 3 4B (Gemma Scope 2, 16k small and big L0) at layers 13 / 17 / 22 x 3 tasks: natural step and titration. Best effort (11 GB cards).",
                         dict(B3.G3_PS), model="gemma-3-4b-pt", cells=[B2.cell(t, L, g4(L, l0)) for L in L4B for l0 in ("small", "big") for t in B3.TASKS3],
                         generic=B2.G3_GENERIC, conditions=B5.BASE_CONDS, directions=td)
    out["P87"] = B2.base("P87", "seed_replicates_gemma3_4b", "Released seed replicate: the 262k medium dictionary and its second training seed at Gemma 3 4B layers 9 / 17 / 22, 3 tasks.",
                         dict(B3.G3_PS), model="gemma-3-4b-pt",
                         cells=[B2.cell(t, L, {"dict": f"gs2_4b_L{L}_262k_medium{s}"}) for L in L4B_SEED for s in ("", "_seed1") for t in B3.TASKS3],
                         generic=B2.G3_GENERIC, conditions=B5.BASE_CONDS, directions=td)
    return out


def queue_text(tag: str, cfgs: list, chains: list, extra_jobs: list, finals: list) -> str:
    """queue/<tag>.yaml. chains: lists of config ids whose stage 1 are chained (one writer per cache entry); the chains run in parallel on different GPUs."""
    L = [f"# GENERATED by scripts/make_batch10_configs.py ({tag}): edit the script, not this file; docs/NEXT_BATCH10_PLAN.md has the readings fixed before the data.",
         f"tag: {tag}", "profile: server", "parallel: true", "prefetch:", "  model_revision: c5ebcd40d208330abc697524c919956e692655cf", "jobs:",
         f"  - {{id: prefetch, kind: script, script: scripts/run_prefetch.py, args: [--queue, queue/{tag}.yaml]}}",
         f"  - {{id: preflight, kind: script, script: scripts/run_preflight.py, gpu: all, args: [--queue, queue/{tag}.yaml, --golden, golden/R2, --per-gpu], depends_on: [prefetch]}}", ""]
    L += [f"  {j}" for j in extra_jobs] + [""]
    dep_train = {c: d for c, d in finals}
    pr = 100
    for chain in chains:
        prev = None
        for c in chain:
            dep = ["preflight"] + dep_train.get(c, []) + ([prev] if prev else [])
            L.append(f"  - {{id: {c}_s1, config: configs/batch10/{c}.yaml, stage: \"1\", priority: {pr}, depends_on: [{', '.join(dep)}]}}")
            prev, pr = f"{c}_s1", pr - 1
    L.append("")
    for c in cfgs:
        L.append(f"  - {{id: {c}_s2, config: configs/batch10/{c}.yaml, stage: \"2\", slices: auto, priority: 50, depends_on: [{c}_s1]}}")
    L.append("")
    prev = None
    for c in cfgs:
        L.append(f"  - {{id: {c}_s3, config: configs/batch10/{c}.yaml, stage: \"3\", workers: auto, priority: 40, depends_on: [{c}_s2{', ' + prev if prev else ''}]}}")
        prev = f"{c}_s3"
    L.append("")
    return "\n".join(L) + "\n"


def queues() -> dict:
    core = ["P78", "P79", "P80", "P81", "P82", "P83", "P84", "P85"]
    ex = [
        "- {id: NAT_BUILD, kind: script, script: scripts/build_natural_sets.py, gpu: none, priority: 130, args: [--all], depends_on: [prefetch]}",
        "- {id: T_klft_L12, kind: script, script: scripts/train_dictionary.py, gpu: one, priority: 118, args: [--mode, klft, --layer, \"12\", --width, 16k, --name, klft_L12_16k, --epochs, \"1\"], depends_on: [preflight]}",
        "- {id: T_klft_L18, kind: script, script: scripts/train_dictionary.py, gpu: one, priority: 118, args: [--mode, klft, --layer, \"18\", --width, 16k, --name, klft_L18_16k, --epochs, \"1\"], depends_on: [preflight]}",
        "- {id: T_skip_L12, kind: script, script: scripts/train_dictionary.py, gpu: one, priority: 120, args: [--mode, skipft, --layer, \"12\", --width, 16k, --name, skipft_L12_16k, --epochs, \"1\"], depends_on: [preflight]}",
        "- {id: T_skip_L18, kind: script, script: scripts/train_dictionary.py, gpu: one, priority: 120, args: [--mode, skipft, --layer, \"18\", --width, 16k, --name, skipft_L18_16k, --epochs, \"1\"], depends_on: [preflight]}",
        "- {id: T_topk40, kind: script, script: scripts/train_topk_seeds.py, gpu: one, priority: 119, args: [--layer, \"12\", --width, 16k, --ks, \"40\", --seeds, \"0,1,2\", --prefix, topkscr], depends_on: [preflight]}",
        "- {id: T_topk80, kind: script, script: scripts/train_topk_seeds.py, gpu: one, priority: 119, args: [--layer, \"12\", --width, 16k, --ks, \"80\", --seeds, \"0,1,2\", --prefix, topkscr], depends_on: [preflight]}",
    ]
    fin = [("P84", ["T_topk40", "T_topk80"]), ("P85", ["T_skip_L12", "T_skip_L18", "T_klft_L12", "T_klft_L18"]), ("P82", ["NAT_BUILD"]), ("P83", ["NAT_BUILD"])]
    text = queue_text("pilot-x14-server", core, [["P79", "P81", "P82", "P84", "P85"], ["P78", "P80", "P83"]], ex, fin)
    tail = ["", "  # label-free dilution test along the cached rotations (CPU), fidelity of the new dictionaries (GPU)"]
    for c in ("P78", "P79"):
        tail.append(f"  - {{id: SE_{c}, kind: script, script: scripts/stein_along_u.py, gpu: one, priority: 30, args: [--config, configs/batch10/{c}.yaml], depends_on: [{c}_s3]}}")
    for c in ("P84", "P85"):
        tail.append(f"  - {{id: PF_{c}, kind: script, script: scripts/run_dict_fidelity.py, gpu: one, priority: 45, args: [--config, configs/batch10/{c}.yaml, --eval-set, generic/pile10k_100x128.json, --diff-pairs, \"256\"], depends_on: [{c}_s2]}}")
    tail.append("")
    for c in core:
        tail.append(f"  - {{id: {c}_fin, config: configs/batch10/{c}.yaml, stage: \"3\", gpu: none, args: [--finalize-only], depends_on: [{c}_s3]}}")
    deps = [f"{c}_fin" for c in core] + ["SE_P78", "SE_P79", "PF_P84", "PF_P85"]
    tail += ["", f"  - {{id: bundle, kind: script, script: scripts/bundle_results.py, args: [--tag, pilot-x14-server, --queue, queue/pilot-x14-server.yaml], after_failed: true, depends_on: [{', '.join(deps)}]}}",
             "  - {id: publish, kind: script, script: scripts/publish_results.py, args: [--tag, pilot-x14-server, --queue, queue/pilot-x14-server.yaml], after_failed: true, depends_on: [bundle]}", ""]
    out = {"pilot-x14-server": text + "\n".join(tail)}
    big = queue_text("pilot-x14b-server", ["P86", "P87"], [["P86", "P87"]], [], [])
    t2 = ["", "  - {id: P86_fin, config: configs/batch10/P86.yaml, stage: \"3\", gpu: none, args: [--finalize-only], depends_on: [P86_s3]}",
          "  - {id: P87_fin, config: configs/batch10/P87.yaml, stage: \"3\", gpu: none, args: [--finalize-only], depends_on: [P87_s3]}",
          "  - {id: bundle, kind: script, script: scripts/bundle_results.py, args: [--tag, pilot-x14b-server, --queue, queue/pilot-x14b-server.yaml], after_failed: true, depends_on: [P86_fin, P87_fin]}",
          "  - {id: publish, kind: script, script: scripts/publish_results.py, args: [--tag, pilot-x14b-server, --queue, queue/pilot-x14b-server.yaml], after_failed: true, depends_on: [bundle]}", ""]
    out["pilot-x14b-server"] = big + "\n".join(t2)
    ts = queue_text("pilot-x15-server", ["P88", "P89"], [["P88"], ["P89"]], [], [])
    t3 = ["", "  - {id: P88_fin, config: configs/batch10/P88.yaml, stage: \"3\", gpu: none, args: [--finalize-only], depends_on: [P88_s3]}",
          "  - {id: P89_fin, config: configs/batch10/P89.yaml, stage: \"3\", gpu: none, args: [--finalize-only], depends_on: [P89_s3]}",
          "  - {id: bundle, kind: script, script: scripts/bundle_results.py, args: [--tag, pilot-x15-server, --queue, queue/pilot-x15-server.yaml], after_failed: true, depends_on: [P88_fin, P89_fin]}",
          "  - {id: publish, kind: script, script: scripts/publish_results.py, args: [--tag, pilot-x15-server, --queue, queue/pilot-x15-server.yaml], after_failed: true, depends_on: [bundle]}", ""]
    out["pilot-x15-server"] = ts + "\n".join(t3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    bad = []
    for k, d in configs().items():
        text = "# GENERATED by scripts/make_batch10_configs.py: edit the script, not this file\n" + yaml.safe_dump(d, sort_keys=False, width=140)
        p = OUT / f"{k}.yaml"
        if a.check:
            if not p.exists() or p.read_text() != text:
                bad.append(p.name)
            continue
        p.write_text(text)
        print("wrote", p.relative_to(REPO_ROOT), f"({len(d['cells'])} cells)")
    for tag, text in queues().items():
        p = REPO_ROOT / "queue" / f"{tag}.yaml"
        if a.check:
            if not p.exists() or p.read_text() != text:
                bad.append(p.name)
        else:
            p.write_text(text)
            print("wrote", p.relative_to(REPO_ROOT))
    if bad:
        print("stale:", bad)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
