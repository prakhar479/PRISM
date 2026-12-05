#!/usr/bin/env bash
# Box P in ONE sbatch (any node, also a FRESH one): batch-5 information ladder on Gemma 2 + Gemma 3 dense (queue pilot-x8b) first, then the Gemma 2 gain atlas / depth
# atlas rerun (queue pilot-x6b: P42, P21). Everything is a thin wrapper around scripts/slurm_batch2.sbatch (venv setup, downloads, preflight, queues in order, publish).
#
#   bash   scripts/slurm_boxp.sbatch --check                 # checks only (login node)
#   sbatch --time=04:00:00 scripts/slurm_boxp.sbatch --smoke  # every code path of BOTH queues, tiny sizes (~2 h)
#   sbatch scripts/slurm_boxp.sbatch                          # the whole thing (~35-45 h on 4 x RTX 2080 Ti); resubmit the same command after a time limit
#   bash   scripts/slurm_boxp.sbatch --record                 # after the job: ONE results branch (named after the last queue) holding the results of both queues
#
# FRESH NODE: the activation caches (/ssd_scratch/$USER/prism) are node-local, the queue's `.done` markers (runs/_queue/<tag>) are on the shared disk. A resubmit that
# lands on ANOTHER node would see 'done' markers for caches that are not there. This wrapper records the node per queue; on a node change it clears the
# cache-producing markers (downloads, preflight, stage 1 / 2, fits) so they rebuild, and REFUSES if stage-3 units were already finished elsewhere (their DAS rotations
# live in the old node's cache: refitting them here would mix two sets of rotations in one run; use a fresh tag or ALLOW_MIXED_ROTATIONS=1).
# Needs ~/.hf_token (gemma-2-2b, gemma-3-1b-pt licences), the repo's golden fixtures (fetched from origin/release if missing), ~300 GiB of node-local scratch.
#SBATCH --job-name=prism-boxp
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=96:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --open-mode=append
set -uo pipefail
SELF_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd)
if [ -n "$SELF_REPO" ] && [ -f "$SELF_REPO/scripts/slurm_batch2.sbatch" ]; then REPO=$SELF_REPO; else REPO=${SLURM_SUBMIT_DIR:-$PWD}; fi
cd "$REPO" || { echo "cannot cd to $REPO"; exit 1; }
MODE=${1:-run}
export QUEUES=${QUEUES:-"queue/pilot-x8b-server.yaml queue/pilot-x6b-server.yaml"}      # the ladder first: it settles the central claim
say() { echo "== $*"; }

# ---- fresh-node bootstrap: golden fixtures (preflight check 5) from the anonymised release branch
EXC="$(git rev-parse --git-common-dir)/info/exclude"; mkdir -p "$(dirname "$EXC")"
if [ -z "${BOXP_SKIP_GOLDEN:-}" ] && [ ! -d golden/R2 ] && ! ls golden_parts/R2.tar.part-* >/dev/null 2>&1; then
  say "golden fixtures missing: fetching them from origin/release"
  if git fetch -q origin release 2>/dev/null && git archive FETCH_HEAD golden_parts 2>/dev/null | tar x; then
    grep -qx 'golden_parts/' "$EXC" 2>/dev/null || echo 'golden_parts/' >> "$EXC"
  else
    echo "ERROR: could not fetch golden_parts from origin/release; run:  git archive origin/release golden_parts | tar x"; exit 1
  fi
fi
for q in $QUEUES; do [ -f "$q" ] || { echo "ERROR: $q is not in this checkout (are you on the batch5-boxp tag?)"; exit 1; }; done

# ---- node guard (only when real work follows)
if [ "$MODE" = "run" ] || [ "$MODE" = "" ]; then
  node=$(hostname -s)
  for q in $QUEUES; do
    tag=$(python3 -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['tag'])" "$q") || exit 1
    m="runs/_queue/$tag"
    if [ -f "$m/.node" ] && [ "$(cat "$m/.node")" != "$node" ]; then
      old=$(cat "$m/.node")
      n3=$(ls "$m"/*_s3*.done 2>/dev/null | wc -l)
      if [ "$n3" -gt 0 ] && [ "${ALLOW_MIXED_ROTATIONS:-0}" != 1 ]; then
        echo "ERROR: queue $tag finished $n3 stage-3 unit(s) on node $old; their DAS rotations are in that node's cache. Continuing on $node would mix two sets of rotations in one run."
        echo "       Resubmit on $old, or start a clean queue (new tag), or ALLOW_MIXED_ROTATIONS=1 if you accept it."
        exit 1
      fi
      say "node changed for $tag ($old -> $node): clearing the cache-producing markers (downloads, preflight, stage 1 / 2, fits) so they rebuild here"
      rm -f "$m"/prefetch.done "$m"/preflight.done "$m"/*_s1*.done "$m"/*_s2*.done "$m"/S_*.done "$m"/T_*.done
    fi
    mkdir -p "$m"; hostname -s > "$m/.node"
  done
fi

[ -n "${BOXP_GUARD_ONLY:-}" ] && { say "guard only: done"; exit 0; }              # (tests)
say "boxp: queues in order: $QUEUES (mode: $MODE) on $(hostname -s)"
exec bash "$REPO/scripts/slurm_batch2.sbatch" "$@"
