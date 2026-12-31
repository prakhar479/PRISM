#!/usr/bin/env bash
# Effective-step batch (docs/GAIN_BATCH_PLAN.md), split into two independent jobs for two 4 x 2080 Ti servers.
#   JOB=A  Gemma 2 9B, plus the Gemma 3 natural-sentence tasks (they keep the CPU cores busy)
#   JOB=B  architecture suite, the three reruns (Gemma 3, Gemma 2, Qwen3), then natural sentences (Gemma 2, Qwen3)
#
#   JOB=A bash   scripts/slurm_gain_batch.sbatch --check      # login node is fine
#   sbatch --export=ALL,JOB=A --time=02:00:00 scripts/slurm_gain_batch.sbatch --smoke   # tiny units + runtime projection
#   sbatch --export=ALL,JOB=B --time=03:00:00 scripts/slurm_gain_batch.sbatch --gate    # JOB=B only: check against the earlier sweep
#   sbatch --export=ALL,JOB=A scripts/slurm_gain_batch.sbatch                           # the job; resubmit to resume
#   JOB=A bash   scripts/slurm_gain_batch.sbatch --pack       # after the job
#   bash scripts/slurm_gain_batch.sbatch --combine gain_batch_A.tar.gz gain_batch_B.tar.gz      # anywhere, no GPU
# NATURAL=0 skips the natural-sentence tasks. If 36 CPUs are refused: add --cpus-per-task=16.
#SBATCH --job-name=gain-batch
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=36
#SBATCH --mem=96G
#SBATCH --time=36:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --open-mode=append
set -uo pipefail
SELF=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd)
if [ -f "$SELF/scripts/gain_batch.py" ]; then REPO=$SELF; else REPO=${SLURM_SUBMIT_DIR:-$PWD}; fi
cd "$REPO" || exit 1
PY=${PY:-$REPO/.venv-harness/bin/python}
MODE=${1:-run}
NATURAL=${NATURAL:-1}

if [ "$MODE" = --combine ]; then                                            # both tarballs -> one analysis
  [ $# -ge 3 ] || { echo "usage: $0 --combine A.tar.gz B.tar.gz"; exit 2; }
  C=results_all/gain_batch; W=$(mktemp -d); mkdir -p "$C"
  for f in "$2" "$3"; do tar -xzf "$f" -C "$W" || exit 1; done
  "$PY" scripts/gain_batch.py merge --out "$W" && "$PY" analysis/gain_batch/table2.py "$W" || exit 1
  cp "$W"/cells.csv "$W"/steps.csv "$C"/; cp -r "$W"/analysis "$C"/
  for u in "$W"/units/*__L*; do cp "$u/meta.json" "$C/$(basename "$u").json" 2>/dev/null; done
  rm -rf "$W"; echo "combined results in $C"; exit 0
fi

case "${JOB:-}" in
  A) FIRST="gemma9"; EXTRA="nat_gemma3"; SECOND="" ;;
  B) FIRST="suite_sp suite_de gemma2 qwen gemma3"; EXTRA=""; SECOND="nat_gemma2 nat_qwen" ;;
  *) echo "set JOB=A or JOB=B"; exit 2 ;;
esac
[ "$NATURAL" = 1 ] || { EXTRA=""; SECOND=""; }
ALL="$FIRST $EXTRA $SECOND"

WORK=${PRISM_WORK:-/ssd_scratch/${USER:-$(id -un)}/prism}
export HF_HOME=${HF_HOME:-$WORK/hf} CUDA_DEVICE_ORDER=PCI_BUS_ID TOKENIZERS_PARALLELISM=false
OUT=${OUT:-$REPO/gain_batch_out_$JOB}          # results and logs: in the repo folder, which every node sees
CACHE=${CACHE:-$WORK/gain_batch_cache_$JOB}    # cached hidden states: big, on scratch, rebuilt if missing
[ -z "${HF_TOKEN:-}" ] && [ -r "$HOME/.hf_token" ] && export HF_TOKEN=$(<"$HOME/.hf_token")
mkdir -p "$OUT" "$HF_HOME"
[ -w "$(dirname "$CACHE")" ] || mkdir -p "$(dirname "$CACHE")" 2>/dev/null || CACHE=$OUT/cache
analyse() { "$PY" analysis/gain_batch/table2.py "$1" || { echo "analysis failed; rerun: $PY analysis/gain_batch/table2.py $1"; return 1; }; }

case "$MODE" in
  --check) if "$PY" -c "import pytest" 2>/dev/null; then "$PY" -m pytest tests/test_gain_batch.py -q -p no:cacheprovider || exit 1
           else echo "WARNING: no pytest in this environment; CPU tests skipped"; fi
           exec "$PY" scripts/gain_batch.py check --out "$OUT" --cache "$CACHE" --presets $ALL ;;
  --smoke) "$PY" scripts/gain_batch.py check --out "$OUT" --presets $ALL && "$PY" scripts/gain_batch.py run --out "$OUT" --cache "$CACHE" --smoke --presets $ALL
           rc=$?; grep -h "unit done\|suffix check\|Error\|WARNING\|SKIPPED" "${OUT}_smoke"/logs/*.log
           analyse "${OUT}_smoke" >/dev/null && echo "analysis: ok" || rc=1
           "$PY" scripts/gain_batch.py project --out "${OUT}_smoke" --presets $ALL; exit $rc ;;
  --gate)  "$PY" scripts/gain_batch.py gate --out "$OUT" --cache "$CACHE" ;;
  --pack)  tar -czf "$HOME/gain_batch_$JOB.tar.gz" -C "$OUT" units logs || exit 1
           echo "send $HOME/gain_batch_$JOB.tar.gz back"; du -h "$HOME/gain_batch_$JOB.tar.gz" ;;
  run)     "$PY" scripts/gain_batch.py run --out "$OUT" --cache "$CACHE" --presets $FIRST $EXTRA; rc=$?; analyse "$OUT"
           if [ -n "$SECOND" ]; then "$PY" scripts/gain_batch.py run --out "$OUT" --cache "$CACHE" --presets $SECOND || rc=1; analyse "$OUT"; fi
           exit $rc ;;
  *) echo "usage: $0 [--check|--smoke|--gate|--pack|--combine A.tar.gz B.tar.gz]"; exit 2 ;;
esac
