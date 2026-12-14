#!/usr/bin/env python
"""Build the natural-language prompt sets of batch 10 (harness/natural.py): country_capital and number_agreement, for one tokenizer.

    python scripts/build_natural_sets.py --tokenizer google/gemma-2-2b --tokenizer-revision <rev>                       # natural_*.jsonl.gz
    python scripts/build_natural_sets.py --tokenizer google/gemma-3-1b-pt --tokenizer-revision <rev> --suffix _g3        # natural_*_g3.jsonl.gz

Needs the real tokenizer (the HF cache of the node is enough). Pairs whose prompts tokenize to different lengths, or whose answers are not one token, are dropped by
the generation loop (recorded as 'length_matching_success'). The behavioural filter is NOT applied here: runs apply f_pilot (strict, min logit difference 2) at stage 1."""
import argparse
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401
from harness import natural as N
from harness import tasks as T
from harness.profile import load_profile

G2, G2_REV = "google/gemma-2-2b", "c5ebcd40d208330abc697524c919956e692655cf"
G3, G3_REV = "google/gemma-3-1b-pt", "fcf18a2a879aab110ca39f8bffbccd5d49d8eb29"
SETTINGS = {"n_train": 300, "n_test": 150, "seed": 0, "candidate_multiplier": 3, "n_shots": 6, "answer_format": "auto", "filter_mode": "strict", "min_logit_diff": 2.0, "gen_kwargs": None}


def build(tok, task: str, tokenizer: str, revision: str, out: Path, suffix: str = "") -> Path:
    s = SETTINGS
    rows = N.build_candidates(task, tok, s["n_train"], s["n_test"], s["n_shots"], s["seed"], s["candidate_multiplier"])
    bad = T.check_invariants(rows)
    if bad:
        raise SystemExit(f"{task}: {len(bad)} invariant violations, e.g. {bad[:3]}")
    gen = {sp: int(s["n_" + sp] * s["candidate_multiplier"]) for sp in ("train", "test")}
    kept = {sp: sum(r["split"] == sp for r in rows) for sp in gen}
    info = {"task": task, "kind": "natural_language_pairs", "settings": dict(s), "tokenizer": {"name": tokenizer, "revision": revision},
            "families": {"natural": {"generated": gen, "kept": kept, "length_matching_success": {sp: round(kept[sp] / gen[sp], 4) for sp in gen}}},
            "source": "harness.natural.build_candidates", "created": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    return T.save_set(rows, out / f"natural_{task}{suffix}.jsonl.gz", info)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", default="google/gemma-2-2b")
    ap.add_argument("--tokenizer-revision", default=None)
    ap.add_argument("--all", action="store_true", help="both tokenizers of batch 10 (Gemma 2 2B, Gemma 3 1B -> *_g3) at their pinned revisions; skips sets that already exist (queue job NAT_BUILD)")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tasks", default=",".join(N.NATURAL_TASKS))
    a = ap.parse_args(argv)
    from transformers import AutoTokenizer
    if a.all:
        out = Path(a.out) if a.out else load_profile("dev").root("data_root") / "prompt_sets"
        for name, rev, suf in ((G2, G2_REV, ""), (G3, G3_REV, "_g3")):
            todo = [t for t in a.tasks.split(",") if not (out / f"natural_{t}{suf}.jsonl.gz").exists()]
            if not todo:
                continue
            tk = AutoTokenizer.from_pretrained(name, revision=rev)
            for task in todo:
                print(f"{task}{suf}: -> {build(tk, task, name, rev, out, suf)}")
        return 0
    if not a.tokenizer_revision:
        raise SystemExit("--tokenizer-revision is required (or --all)")
    tok = AutoTokenizer.from_pretrained(a.tokenizer, revision=a.tokenizer_revision)
    out = Path(a.out) if a.out else load_profile("dev").root("data_root") / "prompt_sets"   # data/prompt_sets of the repo: commit the result, runs refuse a dirty tree
    for task in a.tasks.split(","):
        p = build(tok, task, a.tokenizer, a.tokenizer_revision, out, a.suffix)
        print(f"{task}: -> {p} ({p.stat().st_size / 2**20:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
