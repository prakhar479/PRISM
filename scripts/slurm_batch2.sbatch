#!/usr/bin/env bash
# PRISM batch 2 in ONE Slurm job (docs/NEXT_BATCH_PLAN.md). The queue is whichever queue/pilot-x*-server.yaml this branch holds:
#   branch batch2-atlas   queue/pilot-x1-server.yaml   P20 P21 P22 P28 + fidelity (H3 depth, H4 predictors, H5 two models)
#   branch batch2-repair  queue/pilot-x2-server.yaml   S_* P23-P27 + fidelity (H1 sensitivity repair, H2, H5, H6)
#   batch 3: batch3-mechanism queue/pilot-x3-server.yaml (P30-P33 + gain probe), batch3-repair2 queue/pilot-x4-server.yaml (P34, P36 + noise protocol)
#   batch 4: batch4-train queue/pilot-x5-server.yaml (P40 + fine-tunes), batch4-atlas2 queue/pilot-x6-server.yaml (P42, P21, P43, P44)
#   batch 5: batch5-info-g3 queue/pilot-x7-server.yaml (P50, P53), batch5-info-g2 queue/pilot-x8-server.yaml (P51, P52, P54): the information ladder
# Designed for ~36 h on 4 x RTX 2080 Ti (limit 96 h); exploratory. Resumable: resubmitting skips finished units.
#
#   bash   scripts/slurm_batch2.sbatch --check                          # pre-flight checks only (login node is fine)
#   sbatch --time=04:00:00 scripts/slurm_batch2.sbatch --smoke          # every code path on the real models, tiny sizes (~1-2 h)
#   sbatch scripts/slurm_batch2.sbatch                                  # the whole batch
#   sbatch --export=ALL,ONLY=P23,P27 scripts/slurm_batch2.sbatch        # a subset: experiment ids or job ids + their dependencies
#   sbatch --export=ALL,PRISM_BULK=/scratch/$USER/prism scripts/slurm_batch2.sbatch   # caches spill to a bulk disk
#   bash   scripts/slurm_batch2.sbatch --record                         # after the job: results branch + commit (no push)
#   bash   scripts/slurm_batch2.sbatch --clean-full                     # AFTER results are pushed: delete the activation caches
#
# Read docs/NEXT_BATCH_PLAN.md and docs/BATCH2_RUNBOOK.md first. Needs the Gemma 2, Gemma 3 pt and Gemma 3 it licences on the token's
# account. Downloads ~30-80 GB; caches ~250 GB: keep HF and the caches on /scratch (PRISM_BULK).
#SBATCH --job-name=prism-b2
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=96:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --open-mode=append
set -uo pipefail

# the repo is the script's own checkout when run with `bash` (also inside an interactive Slurm session, where
# SLURM_SUBMIT_DIR points elsewhere); under sbatch the script runs from Slurm's spool copy, so the submit directory is used
SELF_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd)
if [ -n "$SELF_REPO" ] && [ -f "$SELF_REPO/scripts/slurm_batch2.sbatch" ]; then REPO=$SELF_REPO; else REPO=${SLURM_SUBMIT_DIR:-$PWD}; fi
cd "$REPO" || { echo "cannot cd to $REPO"; exit 1; }
export HL_PROFILE=server CUDA_DEVICE_ORDER=PCI_BUS_ID
WORK=${PRISM_WORK:-/ssd_scratch/${USER:-$(id -un)}/prism}
export PRISM_WORK=$WORK
QUEUES=${QUEUES:-$(ls queue/pilot-x*-server.yaml 2>/dev/null | tr "\n" " ")}
MIN_FREE_GIB=${MIN_FREE_GIB:-300}           # free GiB over all cache tiers: downloads (Gemma Scope 2 262k, models) + span / x_hat caches of ~100 dictionaries
ONLY=${ONLY:-}
H=$REPO/.venv-harness/bin/python
MODE=${1:-run}

say() { echo "== $*"; }
gib() { df -Pk "$1" 2>/dev/null | awk 'NR==2 {printf "%d", $4/1048576}'; }

clean_light() {   # temp files and package caches only; activation caches and downloads are kept
  case "$WORK" in /ssd_scratch/?*/*|/*/prism*) ;; *) echo "clean: refusing odd WORK=$WORK"; return 1;; esac
  rm -rf "$WORK/tmp" && mkdir -p "$WORK/tmp"
  rm -rf "$WORK/uv-cache" "$HOME/.cache/pip" "$HOME/.cache/uv" "$HOME/.triton" 2>/dev/null; mkdir -p "$WORK/uv-cache"
  find "$REPO" -name __pycache__ -type d -not -path "$REPO/.venv-harness/*" -prune -exec rm -rf {} + 2>/dev/null
  find "$WORK/hf" -name '*.incomplete' -delete 2>/dev/null
  find "$WORK/cache" ${PRISM_BULK:+"$PRISM_BULK/cache"} -name '*.tmp.*' -type f -delete 2>/dev/null   # half-written files of killed writers (no writer runs now)
  say "light cleanup done: scratch $(gib "$WORK") GiB free, home $(gib "$REPO") GiB free"
}

checks() {   # everything that would otherwise fail hours in; exits non-zero on the first hard problem
  local ok=1
  say "checks on $(hostname) at $(date -Is); repo $REPO"
  local ex; ex="$(git rev-parse --git-common-dir)/info/exclude"; mkdir -p "$(dirname "$ex")"
  grep -qx 'slurm-\*.out' "$ex" 2>/dev/null || echo 'slurm-*.out' >> "$ex"          # job logs never dirty the tree
  grep -qx 'data/prompt_sets/natural_*' "$ex" 2>/dev/null || echo 'data/prompt_sets/natural_*' >> "$ex"   # batch-10 sets are built by the queue itself (gated tokenizers): they must not dirty the tree
  local tag; tag=$(git describe --tags --exact-match 2>/dev/null || true)
  if [ -n "$tag" ]; then say "checkout: $tag ($(git rev-parse --short HEAD))"; else echo "WARNING: HEAD is not a run-* tag ($(git describe --tags --always)); results will not ingest without --allow-untagged"; fi
  local dirty; dirty=$(git status --porcelain)
  if [ -n "$dirty" ]; then echo "ERROR: working tree is dirty (the harness refuses to run):"; echo "$dirty" | head -20; ok=0; fi
  if [ -z "${HF_TOKEN:-}" ] && [ -r "$HOME/.hf_token" ]; then HF_TOKEN=$(<"$HOME/.hf_token"); fi
  if [ -n "${HF_TOKEN:-}" ]; then export HF_TOKEN; say "HF token: found"; else echo "ERROR: HF_TOKEN not set and ~/.hf_token missing (Gemma-2 is gated)"; ok=0; fi
  if [ -n "${HF_TOKEN:-}" ]; then       # gated model repos of the queues: a 401 / 403 now beats a failed prefetch after the node is allocated (network trouble only warns)
    for repo in $(python3 - $QUEUES <<'PYREPO'
import sys, yaml
M = {"gemma-2-2b": "google/gemma-2-2b", "gemma-3-1b-pt": "google/gemma-3-1b-pt", "gemma-3-1b-it": "google/gemma-3-1b-it", "gemma-3-4b-pt": "google/gemma-3-4b-pt"}
out = set()
for qf in sys.argv[1:]:
    try:
        for j in yaml.safe_load(open(qf))["jobs"]:
            if j.get("config"):
                out.add(M.get(yaml.safe_load(open(j["config"])).get("model", "gemma-2-2b")))
    except Exception:
        pass
print(" ".join(sorted(x for x in out if x)))
PYREPO
); do
      code=$(curl -s -o /dev/null -w '%{http_code}' -L -H "Authorization: Bearer $HF_TOKEN" "https://huggingface.co/$repo/resolve/main/config.json" 2>/dev/null || echo 000)
      case "$code" in 200) say "HF access: $repo ok";; 401|403) echo "ERROR: no access to $repo (HTTP $code): accept its licence on the token's account"; ok=0;; *) echo "WARNING: could not check access to $repo (HTTP $code)";; esac
    done
  fi
  for q in $QUEUES; do [ -f "$q" ] || { echo "ERROR: queue $q not in this checkout"; ok=0; }; done
  [ -n "$QUEUES" ] || { echo "ERROR: no queue/pilot-x*-server.yaml in this checkout (wrong branch? batch2-atlas / batch2-repair)"; ok=0; }
  for q in $QUEUES; do           # every config of the queue, its prompt sets and its generic corpus must be in the checkout
    miss=$(python3 - "$q" <<'PYCHK'
import os, sys, yaml
q = yaml.safe_load(open(sys.argv[1]))
miss = set()
for j in q["jobs"]:
    c = j.get("config")
    if not c:
        continue
    if not os.path.exists(c):
        miss.add(c)
        continue
    cfg = yaml.safe_load(open(c))
    for rel in (cfg.get("prompt_sets") or {}).values():
        if not os.path.exists("data/" + rel) and "natural_" not in rel:        # natural_* sets are built by the queue's NAT_BUILD job
            miss.add("data/" + rel)
    g = (cfg.get("generic") or {}).get("set")
    if g and not os.path.exists("data/" + g):
        miss.add("data/" + g)
for f in ("configs/dict_registry.yaml", "data/generic/pile10k_100x128_g3.json"):
    if not os.path.exists(f):
        miss.add(f)
print(" ".join(sorted(miss)))
PYCHK
)
    if [ -n "$miss" ]; then echo "ERROR: $q needs files missing from this checkout: $miss"; ok=0; fi
  done
  ans=$(python3 -c "import json; print(json.load(open('data/prompt_sets/refusal_p13_g3it.meta.json'))['settings']['answers'])" 2>/dev/null)
  [ -z "$ans" ] || [ "$ans" = "model" ] || { echo "ERROR: data/prompt_sets/refusal_p13_g3it is a placeholder (answers: $ans)"; ok=0; }
  if [ -x "$H" ]; then
    "$H" scripts/make_batch2_configs.py --check >/dev/null 2>&1 && say "batch-2 configs: match scripts/make_batch2_configs.py" \
      || echo "WARNING: configs/batch2/*.yaml differ from scripts/make_batch2_configs.py (or the venv is not set up yet)"
  fi
  if [ -d golden/R2 ] || ls golden_parts/R2.tar.part-* >/dev/null 2>&1; then say "golden fixtures: present"
  else echo "ERROR: no golden/R2 and no golden_parts/ (preflight check 5 would fail every queue)"; ok=0; fi
  say "disk: scratch $WORK $(gib "$WORK") GiB free, home $(gib "$REPO") GiB free"
  [ "$(gib "$WORK" 2>/dev/null || echo 0)" -ge 15 ] || echo "WARNING: < 15 GiB free on the scratch disk; the queue pauses below its floor (see storage_report.py)"
  [ $ok = 1 ]
}

if [ "$MODE" = "--record" ]; then          # after the job (login node): commit the published results on a results branch
  for q in $QUEUES; do
    tag=$(python3 -c "import yaml; print(yaml.safe_load(open('$q'))['tag'])" 2>/dev/null || echo pilot-x-server)
    [ -f "results_server/$tag/PUBLISHED.json" ] || { echo "ERROR: results_server/$tag/PUBLISHED.json missing (did publish run?)"; exit 1; }
  done
  br="results/b2-${tag#pilot-}-$(git describe --tags --always)"
  git switch -c "$br" || exit 1
  git add -f results_server && git commit -m "batch-2 results ($(hostname), $(date -Is))" || exit 1
  say "committed on $br; push with: git push -u origin $br   (then tell DEV the branch name)"
  exit 0
fi
if [ "$MODE" = "--clean-full" ]; then
  say "full cleanup: activation caches under $WORK/cache (the Hugging Face download is kept)"
  case "$WORK" in /ssd_scratch/?*/*|/*/prism*) rm -rf "$WORK/cache" && mkdir -p "$WORK/cache";; *) echo "refusing odd WORK=$WORK"; exit 1;; esac
  clean_light; exit 0
fi
checks || exit 1
if [ "$MODE" = "--check" ]; then say "checks passed (no GPU work started)"; exit 0; fi

nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || { echo "ERROR: no GPUs visible"; exit 1; }
QPID=
on_signal() { say "signal at $(date -Is): stopping the queue (resubmit to continue)"; [ -n "$QPID" ] && kill -TERM "$QPID" 2>/dev/null && wait "$QPID" 2>/dev/null; clean_light; exit 143; }
trap on_signal TERM INT

bash scripts/setup_server.sh || { echo "ERROR: setup failed"; exit 1; }      # idempotent: venv, lock, env check, golden, probe
$H scripts/storage_report.py || true
# fail in seconds, not after hours paused: the pilot's downloads and stage-2 caches need ~110 GiB (MIN_FREE_GIB)
FREE=$($H -c "from harness.profile import load_profile; from harness.cache import free_gib; p=load_profile('server'); \
roots=[p.root('cache_root'), *p.spill_roots()]; import os; seen={}; [seen.setdefault(os.stat(r if r.exists() else r.parent).st_dev, free_gib(r)) for r in roots]; print(int(sum(seen.values())))" 2>/dev/null || echo 0)
say "free over the cache tiers: ${FREE} GiB (need ${MIN_FREE_GIB})"
if [ "${FREE:-0}" -lt "$MIN_FREE_GIB" ]; then
  echo "ERROR: only ${FREE} GiB free for caches. Free space on $WORK, or add a bulk disk: export PRISM_BULK=/scratch/\$USER/prism"
  echo "       (and PRISM_MIGRATE_HF=1 to move the model download there) before sbatch; MIN_FREE_GIB=<n> overrides this check."
  exit 1
fi

if [ -n "$ONLY" ]; then     # pilot ids (P0,P11) or job ids -> those jobs plus everything they depend on (transitively)
  ONLY=$($H - "$ONLY" ${QUEUES%% *} <<'PY'
import sys, yaml
want, q = set(sys.argv[1].split(",")), yaml.safe_load(open(sys.argv[2]))
jobs = {j["id"]: j for j in q["jobs"]}
sel = {i for i in jobs if i in want or i.split("_")[0] in want or (i.startswith("PF_") and i[3:] in want)}
todo = list(sel)
while todo:
    for d in jobs[todo.pop()].get("depends_on", []):
        if d not in sel and d not in ("bundle", "publish"):
            sel.add(d); todo.append(d)
sel |= {"bundle", "publish"}
print(",".join(i for i in jobs if i in sel))
PY
)
  say "ONLY expands to: $ONLY"
fi

if [ "$MODE" = "--smoke" ]; then   # every batch-2 code path on the REAL models, tiny sizes, isolated caches; ~1-2 h on 4 GPUs
  SMK="$WORK/smoke"; rm -rf "$SMK"; mkdir -p "$SMK/logs"
  export HL_CACHE_ROOT="$SMK/cache" HL_RUNS_ROOT="$SMK/runs"     # smoke caches never reach the real run
  Q1=${QUEUES%% *}
  say "smoke: prefetch (real downloads, shared with the full run)"
  for Qp in $QUEUES; do $H scripts/run_prefetch.py --queue "$Qp" || { echo "ERROR: prefetch failed ($Qp)"; exit 1; }; done
  lane() {   # lane <gpu> <cmd...>: run commands one after another on one GPU, each logged; a failure is recorded, not fatal
    local g=$1; shift
    for c in "$@"; do
      local log="$SMK/logs/$(echo "$c" | tr -c 'A-Za-z0-9_.-' '_' | cut -c1-90)_$RANDOM.log"
      if CUDA_VISIBLE_DEVICES=$g bash -c "$c" > "$log" 2>&1; then echo "SMOKE OK   gpu$g  $c"
      else echo "SMOKE FAIL gpu$g  $c  (log: $log)"; echo "$c" > "$log.FAILED"; fi
    done
  }
  R="$H -m harness.run --profile server --smoke --config"
  PF="$H scripts/run_dict_fidelity.py --n-windows 4 --n-boot 50"
  G2REV=c5ebcd40d208330abc697524c919956e692655cf; G3REV=fcf18a2a879aab110ca39f8bffbccd5d49d8eb29
  for Qs in $QUEUES; do        # one recipe per queue of the checkout, in order (Box P holds two queues)
  tag=$($H -c "import yaml; print(yaml.safe_load(open('$Qs'))['tag'])")
  case "$tag" in
    pilot-x1-server)
      lane 0 "$R configs/batch2/P20.yaml --only-sae gs2_1b_all_L0_ --only-sae gs2_1b_all_L13_ --only-sae gs2_1b_all_L25_" &
      lane 1 "$R configs/batch2/P22.yaml --only-sae gs2_1bit_all_L0_ --only-sae gs2_1bit_all_L13_" \
             "$PF --config configs/batch2/P22.yaml --only-sae gs2_1bit_all_L13_ --eval-set generic/pile10k_100x128_g3.json --extras" &
      lane 2 "$R configs/batch2/P28.yaml --only-sae gs2_1b_L7_65k --only-sae gs2_1b_L22_262k" \
             "$PF --config configs/batch2/P28.yaml --only-sae gs2_1b_L22_262k --eval-set generic/pile10k_100x128_g3.json" &
      lane 3 "$R configs/batch2/P21.yaml --only-sae layer=2 --only-sae layer=24" \
             "$PF --config configs/batch2/P21.yaml --only-sae layer=24 --extras" &
      wait ;;
    pilot-x2-server)
      # phase 1: the Fisher (smoke corpus) and the fine-tunes the add-on cells read
      lane 0 "$H scripts/fit_sensitivity.py --smoke --model gemma-2-2b --revision $G2REV --layers 6 12 18 24" &
      lane 1 "$H scripts/fit_sensitivity.py --smoke --model gemma-3-1b-pt --revision $G3REV --layers 7 13 17 22 --generic generic/pile10k_6000x128_skip100_g3.json" &
      lane 2 "$H scripts/train_dictionary.py --steps 3 --mode klft --layer 18 --width 16k --name klft_L18_16k" &
      lane 3 "$H scripts/train_dictionary.py --steps 3 --mode klft --layer 12 --width 16k --name klft_L12_16k" &
      wait
      # phase 2: one subset of every experiment, covering every add-on kind, both models, the layer sweep and the fidelity job
      lane 0 "$R configs/batch2/P23.yaml --only-sae addon=NONE --only-sae addon=lin --only-sae addon=sens2 --only-sae addon=osens2 --only-sae addon=fis2 --only-sae addon=ofis2 --only-sae addon=var2 --only-sae addon=ovar2 --only-sae addon=rnd2 --only-sae addon=ornd2" \
             "$PF --config configs/batch2/P23.yaml --only-sae addon=sens2 --only-sae addon=NONE --extras" &
      lane 1 "$R configs/batch2/P27.yaml --only-sae addon=clin --only-sae addon=mlp1024 --only-sae addon=cmlp1024 --only-sae addon=sens32 --only-sae dict=trained:" \
             "$PF --config configs/batch2/P27.yaml --only-sae addon=clin --only-sae dict=trained:" &
      lane 2 "$R configs/batch2/P25.yaml --only-sae layer=6 --only-sae layer=24" &
      lane 3 "$R configs/batch2/P26.yaml --only-sae layer=13" "$R configs/batch2/P24.yaml --only-sae addon=sens8" \
             "$PF --config configs/batch2/P26.yaml --only-sae layer=13 --eval-set generic/pile10k_100x128_g3.json" &
      wait ;;
    pilot-x3-server)
      # phase 1: the PCA dictionaries the baseline cells read (smoke corpus) and the placebo stages the gain probe reads
      lane 0 "$H scripts/fit_pca_dict.py --windows 40 --model gemma-3-1b-pt --revision $G3REV --layers 7 13 --ranks 64 256 --generic generic/pile10k_6000x128_skip100_g3.json --prefix pca_g3" \
             "$R configs/batch3/P35.yaml --only-sae task=people_cities,layer=24" \
             "CUDA_VISIBLE_DEVICES= $H scripts/gain_probe.py --config configs/batch3/P35.yaml --smoke --only-sae task=people_cities,layer=24,addon=NONE" &
      lane 1 "$R configs/batch3/P32.yaml --stage 1 --only-sae layer=13 --only-sae layer=3" "$R configs/batch3/P32.yaml --stage 2 --only-sae layer=13 --only-sae layer=3" \
             "CUDA_VISIBLE_DEVICES= $H scripts/gain_probe.py --config configs/batch3/P32.yaml --smoke --all-test --only-sae layer=13 --only-sae layer=3" &
      lane 2 "$R configs/batch3/P30.yaml --only-sae layer=13 --only-sae layer=22" \
             "CUDA_VISIBLE_DEVICES= $H scripts/gain_probe.py --config configs/batch3/P30.yaml --smoke --only-sae layer=13" \
             "$PF --config configs/batch3/P30.yaml --only-sae layer=13 --eval-set generic/pile10k_100x128_g3.json --protocol --diff-pairs 4" &
      lane 3 "$R configs/batch3/P31.yaml --only-sae layer=13,addon=gain --only-sae layer=13,addon=gaind --only-sae layer=13,addon=NONE --only-sae layer=13,addon=dgain --only-sae layer=13,addon=mgain" \
             "$PF --config configs/batch3/P31.yaml --only-sae layer=13,addon=gain --eval-set generic/pile10k_100x128_g3.json" &
      wait
      lane 0 "$R configs/batch3/P33.yaml --only-sae dict=trained:pca_g3_L13_r64 --only-sae dict=trained:pca_g3_L7_r256" \
             "$PF --config configs/batch3/P33.yaml --only-sae dict=trained:pca_g3_L13_r64 --eval-set generic/pile10k_100x128_g3.json" &
      wait ;;
    pilot-x4-server)
      # phase 1: the Fisher (smoke corpus)
      lane 0 "$H scripts/fit_sensitivity.py --smoke --model gemma-2-2b --revision $G2REV --layers 12 18" &
      lane 1 "$H scripts/fit_sensitivity.py --smoke --model gemma-3-1b-pt --revision $G3REV --layers 7 13 17 22 --generic generic/pile10k_6000x128_skip100_g3.json" &
      wait
      # phase 2: every add-on kind of the batch-3 design on both models, fidelity, and the noise protocol
      lane 0 "$R configs/batch3/P34.yaml --only-sae layer=13,addon=NONE --only-sae layer=13,addon=wsens8 --only-sae layer=13,addon=owsens32 --only-sae layer=13,addon=rnd32s0 --only-sae layer=13,addon=rnd32s4 --only-sae layer=13,addon=gain --only-sae layer=13,addon=ovar1152 --only-sae layer=13,addon=ofis32 --only-sae layer=13,addon=lin" \
             "$PF --config configs/batch3/P34.yaml --only-sae layer=13,addon=wsens8 --eval-set generic/pile10k_100x128_g3.json" &
      lane 1 "$R configs/batch3/P36.yaml --only-sae layer=12,addon=NONE --only-sae layer=12,addon=wsens8 --only-sae layer=12,addon=rnd32s1 --only-sae layer=12,addon=ovar2304 --only-sae layer=12,addon=gain" \
             "$PF --config configs/batch3/P36.yaml --only-sae layer=12,addon=NONE --protocol" &
      lane 2 "$PF --config configs/batch2/P20.yaml --only-sae gs2_1b_all_L13_ --eval-set generic/pile10k_100x128_g3.json --protocol" &
      lane 3 "$PF --config configs/batch2/P21.yaml --only-sae layer=12 --protocol" &
      wait ;;
    pilot-x5-server)
      # phase 1: the fine-tunes P40 reads (layer 18 only in the smoke: 3 optimizer steps each, the real models)
      T="$H scripts/train_dictionary.py --steps 3 --layer 18 --width 16k"
      lane 0 "$T --mode klft --name klft_L18_16k" "$T --mode klft --diff-coef 3 --name klftd3_L18_16k" &
      lane 1 "$T --mode mseft --name mseft_L18_16k" "$T --mode klft --diff-coef 10 --name klftd10_L18_16k" &
      lane 2 "$T --mode klft --diff-coef 1 --name klftd1_L18_16k" "$H scripts/train_dictionary.py --steps 3 --layer 24 --width 16k --mode klft --diff-coef 1 --name smoke_klftd1_L24_16k" &
      lane 3 "$T --mode mseft --diff-coef 1 --name mseftd1_L18_16k" &
      wait
      # phase 2: every dictionary of the experiment, plain and with the gain; the gain probe and the fidelity job
      lane 0 "$R configs/batch4/P40.yaml --only-sae task=add_chain,layer=18" \
             "CUDA_VISIBLE_DEVICES= $H scripts/gain_probe.py --config configs/batch4/P40.yaml --smoke --only-sae task=add_chain,layer=18" &
      lane 2 "$PF --config configs/batch4/P40.yaml --only-sae task=add_chain,layer=18,addon=NONE --eval-set generic/pile10k_100x128.json --diff-pairs 4" &
      wait ;;
    pilot-x6-server)
      lane 0 "$H scripts/fit_pca_dict.py --windows 40 --model gemma-2-2b --revision $G2REV --layers 6 12 --ranks 64 256 --generic generic/pile10k_6000x128_skip100.json --prefix pca_g2" &
      lane 1 "$R configs/batch4/P44.yaml --stage 1 --only-sae layer=12 --only-sae layer=6" "$R configs/batch4/P44.yaml --stage 2 --only-sae layer=12 --only-sae layer=6" \
             "CUDA_VISIBLE_DEVICES= $H scripts/gain_probe.py --config configs/batch4/P44.yaml --smoke --all-test --only-sae layer=12 --only-sae layer=6" &
      lane 2 "$R configs/batch4/P42.yaml --only-sae task=people_cities,layer=12 --only-sae task=add_chain,layer=18" \
             "CUDA_VISIBLE_DEVICES= $H scripts/gain_probe.py --config configs/batch4/P42.yaml --smoke --only-sae task=people_cities,layer=12" \
             "$PF --config configs/batch4/P42.yaml --only-sae task=people_cities,layer=12,addon=gain --eval-set generic/pile10k_100x128.json --protocol --diff-pairs 4" &
      lane 3 "$R configs/batch2/P21.yaml --only-sae layer=2 --only-sae layer=24" \
             "$PF --config configs/batch2/P21.yaml --only-sae layer=24 --protocol --diff-pairs 4" &
      wait
      lane 0 "$R configs/batch4/P43.yaml --only-sae dict=trained:pca_g2_L12_r64 --only-sae dict=trained:pca_g2_L6_r256" \
             "$PF --config configs/batch4/P43.yaml --only-sae dict=trained:pca_g2_L12_r64 --eval-set generic/pile10k_100x128.json" &
      wait ;;
    pilot-x6b-server)          # Box P, second queue: P42 (gain atlas, Gemma 2) and P21 (depth atlas) from scratch on a fresh node
      lane 0 "$R configs/batch4/P42.yaml --only-sae task=people_cities,layer=12 --only-sae task=add_chain,layer=18" \
             "CUDA_VISIBLE_DEVICES= $H scripts/gain_probe.py --config configs/batch4/P42.yaml --smoke --only-sae task=people_cities,layer=12" &
      lane 1 "$R configs/batch2/P21.yaml --only-sae layer=2 --only-sae layer=24" &
      wait ;;
    pilot-x9-server)           # final box: oracle-scaled along-U write-back (3 estimators) + lin controls
      lane 0 "$R configs/batch6/P60.yaml --only-sae task=people_cities,layer=13" \
             "CUDA_VISIBLE_DEVICES= $H scripts/gain_probe.py --config configs/batch6/P60.yaml --smoke --only-sae task=people_cities,layer=13" &
      lane 1 "$R configs/batch6/P62.yaml --only-sae task=people_cities,layer=13,addon=NONE --only-sae task=people_cities,layer=13,addon=plin --only-sae task=people_cities,layer=13,addon=linr4 --only-sae task=people_cities,layer=13,addon=slin" \
             "$PF --config configs/batch6/P62.yaml --only-sae task=people_cities,layer=13,addon=linr64 --eval-set generic/pile10k_100x128_g3.json --diff-pairs 4" &
      lane 2 "$R configs/batch6/P61.yaml --only-sae task=add_chain,layer=18" &
      lane 3 "$R configs/batch6/P63.yaml --only-sae task=add_chain,layer=18,addon=lin --only-sae task=add_chain,layer=18,addon=rlin --only-sae task=add_chain,layer=18,addon=linr256" &
      wait ;;
    pilot-x14-server)          # spliced / steering / natural / seeds / skip box (batch 10): train the small dictionaries first, then one subset of every config
      lane 0 "$H scripts/train_dictionary.py --steps 3 --mode skipft --layer 12 --width 16k --name skipft_L12_16k" "$H scripts/train_dictionary.py --steps 3 --mode klft --layer 12 --width 16k --name klft_L12_16k" &
      lane 1 "$H scripts/train_topk_seeds.py --steps 3 --layer 12 --width 16k --ks 40 --seeds 0 --prefix topkscr" &
      wait
      $H scripts/build_natural_sets.py --all || echo "SMOKE FAIL natural sets"
      lane 0 "$R configs/batch10/P79.yaml --only-sae task=people_cities,layer=12" "CUDA_VISIBLE_DEVICES= $H scripts/stein_along_u.py --config configs/batch10/P79.yaml --smoke --rows 200 --cov-rows 400 --only-sae task=people_cities,layer=12" &
      lane 1 "$R configs/batch10/P80.yaml --only-sae task=people_cities,layer=15,addon=NONE --only-sae task=people_cities,layer=15,addon=isot" &
      lane 2 "$R configs/batch10/P82.yaml --only-sae task=country_capital,layer=12,addon=NONE --only-sae task=number_agreement,layer=12,addon=isot" &
      lane 3 "$R configs/batch10/P84.yaml --only-sae task=people_cities,dict=trained:topkscr_s0_k40_L12_16k" "$R configs/batch10/P85.yaml --only-sae task=people_cities,dict=trained:skipft_L12_16k --only-sae task=people_cities,dict=trained:klft_L12_16k" &
      wait ;;
    pilot-x14b-server)         # Gemma 3 4B (needs HF access to google/gemma-3-4b-pt)
      lane 0 "$R configs/batch10/P86.yaml --only-sae task=people_cities,dict=gs2_4b_all_L17_16k_small" &
      lane 1 "$R configs/batch10/P87.yaml --only-sae task=people_cities,dict=gs2_4b_L17_262k_medium" &
      wait ;;
    pilot-x15-server)          # trained steering vector (batch 11): the direction in U is fitted on the train pairs, one cell per config
      lane 0 "$R configs/batch10/P88.yaml --only-sae task=ioi_control,layer=15,addon=NONE --only-sae task=ioi_control,layer=15,addon=lin" &
      lane 1 "$R configs/batch10/P89.yaml --only-sae task=people_cities,layer=12,addon=NONE" &
      wait ;;
    pilot-x13-server)          # generality + calibration box: one cell per config path
      lane 0 "$R configs/batch9/P73.yaml --only-sae task=people_cities,layer=18,l0=40 --only-sae task=add_chain,layer=6,l0=70" \
             "CUDA_VISIBLE_DEVICES= $H scripts/perturbation_gain.py --config configs/batch9/P73.yaml --smoke --rows 200 --only-sae task=people_cities,layer=18,l0=40" \
             "$R configs/batch9/P76.yaml --only-sae task=people_cities,layer=15" "CUDA_VISIBLE_DEVICES= $H scripts/gain_probe.py --config configs/batch9/P76.yaml --smoke --only-sae task=people_cities,layer=15" &
      lane 1 "$R configs/batch9/P72.yaml --only-sae task=people_cities,dict=sb_topk_4k_L12_l040 --only-sae task=add_chain,dict=sb_gated_65k_L12_t2" &
      lane 2 "$R configs/batch9/P74.yaml --only-sae task=people_cities,layer=15,addon=NONE --only-sae task=people_cities,layer=15,addon=isot --only-sae task=people_cities,layer=15,addon=lin" &
      lane 3 "CUDA_VISIBLE_DEVICES= $H scripts/toy_sparse_shrinkage.py --smoke --out $SMK/toy --workers 1" \
             "$R configs/batch9/P75.yaml --only-sae task=add_chain,layer=18,addon=NONE --only-sae task=add_chain,layer=18,addon=isot" \
             "$PF --config configs/batch9/P72.yaml --only-sae task=people_cities,dict=sb_topk_4k_L12_l040 --eval-set generic/pile10k_100x128.json --diff-pairs 4" &
      wait ;;
    pilot-x12-server)          # architecture box: one dictionary per architecture, plain + ladder + titration
      lane 0 "$R configs/batch8/P70.yaml --only-sae task=people_cities,dict=sb_standard_16k_L12_l054 --only-sae task=people_cities,dict=sb_topk_16k_L12_l040 --only-sae task=people_cities,dict=sb_jumprelu_16k_L12_l040" &
      lane 1 "$R configs/batch8/P70.yaml --only-sae task=add_chain,dict=sb_batchtopk_16k_L12_l080 --only-sae task=add_chain,dict=sb_gated_16k_L12_l083 --only-sae task=add_chain,dict=sb_matryoshka_16k_L12_l040" &
      lane 2 "$R configs/batch8/P71.yaml --only-sae task=people_cities,dict=sb_p_anneal_16k_L12_l054,addon=lin --only-sae task=people_cities,dict=sb_p_anneal_16k_L12_l054,addon=isot" \
             "$PF --config configs/batch8/P70.yaml --only-sae task=people_cities,dict=sb_topk_16k_L12_l040 --eval-set generic/pile10k_100x128.json --diff-pairs 4" &
      lane 3 "CUDA_VISIBLE_DEVICES= $H scripts/threshold_stats.py --config configs/batch8/P70.yaml --smoke --only-sae task=people_cities,dict=sb_jumprelu_16k_L12_l040" &
      wait ;;
    pilot-x11-server)          # scale-statistics atlas: stage 1 of two layers + the CPU threshold_stats job
      lane 0 "$R configs/batch7/P68.yaml --only-sae layer=13,addon=NONE --only-sae layer=13,addon=isot" \
             "CUDA_VISIBLE_DEVICES= $H scripts/threshold_stats.py --config configs/batch7/P68.yaml --smoke --only-sae layer=13,addon=NONE" &
      lane 1 "$R configs/batch7/P69.yaml --only-sae layer=12,addon=NONE --only-sae layer=12,addon=isot" \
             "CUDA_VISIBLE_DEVICES= $H scripts/threshold_stats.py --config configs/batch7/P69.yaml --smoke --only-sae layer=12,addon=NONE" &
      wait ;;
    pilot-x10-server)          # controls box: iso / mirror / near / far slin + true scaled write-back
      lane 0 "$R configs/batch7/P64.yaml --only-sae task=people_cities,layer=13,addon=NONE --only-sae task=people_cities,layer=13,addon=iso --only-sae task=people_cities,layer=13,addon=mslin" \
             "CUDA_VISIBLE_DEVICES= $H scripts/gain_probe.py --config configs/batch7/P64.yaml --smoke --only-sae task=people_cities,layer=13" &
      lane 1 "$R configs/batch7/P64.yaml --only-sae task=people_cities,layer=13,addon=nrslin --only-sae task=people_cities,layer=13,addon=fslin --only-sae task=people_cities,layer=13,addon=isot" \
             "CUDA_VISIBLE_DEVICES= $H scripts/threshold_stats.py --config configs/batch7/P64.yaml --smoke --only-sae task=people_cities,layer=13" &
      lane 3 "$R configs/batch7/P66.yaml --only-sae task=people_cities,layer=15" "$R configs/batch7/P67.yaml --only-sae task=add_chain,layer=18" &
      lane 2 "$R configs/batch7/P65.yaml --only-sae task=add_chain,layer=18,addon=hslin --only-sae task=add_chain,layer=18,addon=lin --only-sae task=add_chain,layer=18,addon=slin --only-sae task=add_chain,layer=18,addon=mslin" \
             "$PF --config configs/batch7/P65.yaml --only-sae task=add_chain,layer=18,addon=iso --eval-set generic/pile10k_100x128.json --diff-pairs 4" &
      wait ;;
    pilot-x7-server)
      lane 0 "$R configs/batch5/P50.yaml --only-sae task=people_cities,layer=13" \
             "CUDA_VISIBLE_DEVICES= $H scripts/gain_probe.py --config configs/batch5/P50.yaml --smoke --only-sae task=people_cities,layer=13" &
      lane 1 "$R configs/batch5/P50.yaml --only-sae task=entity_track,layer=22,addon=NONE --only-sae task=entity_track,layer=22,addon=zlin --only-sae task=entity_track,layer=22,addon=thr0" \
             "$PF --config configs/batch5/P50.yaml --only-sae task=people_cities,layer=13,addon=zlin --eval-set generic/pile10k_100x128_g3.json --diff-pairs 4" &
      lane 2 "$R configs/batch5/P53.yaml --only-sae layer=12" \
             "CUDA_VISIBLE_DEVICES= $H scripts/gain_probe.py --config configs/batch5/P53.yaml --smoke --only-sae layer=12" &
      lane 3 "$R configs/batch5/P50.yaml --only-sae task=ioi_control,layer=7,addon=lin --only-sae task=ioi_control,layer=7,addon=linxh --only-sae task=ioi_control,layer=7,addon=clin --only-sae task=ioi_control,layer=7,addon=thr50" &
      wait ;;
    pilot-x8-server|pilot-x8b-server)
      lane 0 "$R configs/batch5/P51.yaml --only-sae task=add_chain,layer=18" \
             "CUDA_VISIBLE_DEVICES= $H scripts/gain_probe.py --config configs/batch5/P51.yaml --smoke --only-sae task=add_chain,layer=18" &
      lane 1 "$R configs/batch5/P52.yaml --only-sae task=people_cities,layer=13" \
             "$PF --config configs/batch5/P52.yaml --only-sae task=people_cities,layer=13,addon=zlin --eval-set generic/pile10k_100x128_g3.json --diff-pairs 4" &
      lane 2 "$R configs/batch5/P54.yaml --only-sae task=people_cities,layer=12" \
             "$PF --config configs/batch5/P54.yaml --only-sae task=people_cities,layer=12,addon=lin --eval-set generic/pile10k_100x128.json --diff-pairs 4" &
      lane 3 "$R configs/batch5/P51.yaml --only-sae task=entity_track,layer=6,addon=NONE --only-sae task=entity_track,layer=6,addon=zlin --only-sae task=entity_track,layer=6,addon=thr0" &
      wait ;;
    *) echo "ERROR: no smoke recipe for queue tag $tag"; exit 1 ;;
  esac
  done
  n_fail=$(ls "$SMK"/logs/*.FAILED 2>/dev/null | wc -l)
  say "smoke finished: $(ls "$SMK"/logs/*.log | wc -l) commands, $n_fail failed (logs kept in $SMK/logs)"
  rm -rf "$SMK/cache"                                             # caches and smoke runs are throwaway; logs stay
  [ "$n_fail" = 0 ] && say "smoke passed: launch the full job with  sbatch scripts/slurm_batch2.sbatch" && exit 0
  exit 1
fi

declare -A RC
for q in $QUEUES; do
  tag=$($H -c "import yaml; print(yaml.safe_load(open('$q'))['tag'])")
  rm -f "runs/_queue/$tag/bundle.done" "runs/_queue/$tag/publish.done"     # always re-bundle / re-publish what exists now
  say "queue $q: plan"
  $H scripts/plan_runs.py --queue "$q" --profile server 2>&1 | grep -v "stage 2:" || true
  say "queue $q: start $(date -Is)"
  $H scripts/run_queue.py --queue "$q" --gpus auto --retry-failed ${ONLY:+--only "$ONLY"} &
  QPID=$!; wait "$QPID"; RC[$q]=$?; QPID=
  say "queue $q: exit ${RC[$q]} at $(date -Is)"          # a failed queue does not stop the next one; each is resumable
done

say "summary"
for q in $QUEUES; do
  tag=$($H -c "import yaml,sys; print(yaml.safe_load(open('$q'))['tag'])")
  pub="results_server/$tag/PUBLISHED.json"
  echo "-- $q (tag $tag): exit ${RC[$q]}; status: runs/_queue/$tag/queue_status.md"
  if [ -f "$pub" ]; then
    $H -c "import json; d=json.load(open('$pub')); [print(f\"   {r['exp_id']:5s} {r['run_hash']}  {r['status']}{'  SMOKE' if r.get('smoke') else ''}\") for r in d['runs']]"
  else
    echo "   not published (see the queue status)"
  fi
done
clean_light
cat <<EOF
== next (see docs/BATCH2_RUNBOOK.md, 'After'):
   bash scripts/slurm_batch2.sbatch --record          # results branch results/b2-<queue>-<tag> with results_server/ committed
   git push -u origin HEAD
   # if any *_fin job failed: also  git add -f runs/P* runs/_queue  (before pushing)
EOF
for q in $QUEUES; do [ "${RC[$q]}" = 0 ] || exit 1; done
exit 0
