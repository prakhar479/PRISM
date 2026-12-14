#!/usr/bin/env bash
# One-time preparation for queues pilot-x14-server / pilot-x14b-server (run on the server, in the repo, BEFORE the queues):
#   builds the natural-language prompt sets with the real Gemma tokenizers (gated: needs HF access) and commits them, because runs refuse a dirty tree.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv-harness/bin/python}
$PY scripts/build_natural_sets.py --tokenizer google/gemma-2-2b --tokenizer-revision c5ebcd40d208330abc697524c919956e692655cf
$PY scripts/build_natural_sets.py --tokenizer google/gemma-3-1b-pt --tokenizer-revision fcf18a2a879aab110ca39f8bffbccd5d49d8eb29 --suffix _g3
git add data/prompt_sets/natural_*
git commit -m "Natural-language prompt sets for batch 10 (country_capital, number_agreement; Gemma 2 and Gemma 3 tokenizers)"
echo "prepared: now run the queues (see docs/NEXT_BATCH10_PLAN.md)"
