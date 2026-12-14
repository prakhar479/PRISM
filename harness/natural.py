"""Two NATURAL-LANGUAGE minimal-pair tasks (batch 10), built like the pilot's templated tasks (same row schema, same few-shot prefix convention) but from ordinary
facts and grammar instead of synthetic bindings. Pure Python, no model: the model-based behavioural filter (f_pilot) is applied at run time as for every other task.

  country_capital   factual recall.  'The capital of France is' -> ' Paris' / 'The capital of Italy is' -> ' Rome'.  A and B differ in the country (one token when both
                    names tokenize to the same length: the tokenizer check of st.tokenize_pairs drops the rest).  Candidate answers: the capitals.
  number_agreement  subject-verb agreement with an attractor.  'The author of the books' -> ' is' / 'The authors of the books' -> ' are'.  A and B differ in the number of the
                    head noun only; the attractor noun keeps its (opposite) number, so the answer cannot be read off the nearest noun.  Candidates: ' is', ' are'.

Each task draws its few-shot lines first (excluded from the pairs) and then disjoint train and test pools, exactly as harness.tasks.build_family_candidates does."""
from __future__ import annotations

import itertools
import random
from typing import Dict, List, Optional, Sequence, Set, Tuple

from src.data import synthetic_tasks as st

NATURAL_TASKS = ("country_capital", "number_agreement")

COUNTRIES: Tuple[Tuple[str, str], ...] = (
    ("France", "Paris"), ("Italy", "Rome"), ("Germany", "Berlin"), ("Spain", "Madrid"), ("England", "London"), ("Russia", "Moscow"), ("Egypt", "Cairo"),
    ("Japan", "Tokyo"), ("China", "Beijing"), ("India", "Delhi"), ("Peru", "Lima"), ("Norway", "Oslo"), ("Austria", "Vienna"), ("Greece", "Athens"),
    ("Poland", "Warsaw"), ("Ireland", "Dublin"), ("Portugal", "Lisbon"), ("Cuba", "Havana"), ("Canada", "Ottawa"), ("Australia", "Canberra"),
    ("Belgium", "Brussels"), ("Sweden", "Stockholm"), ("Finland", "Helsinki"), ("Switzerland", "Bern"), ("Korea", "Seoul"), ("Vietnam", "Hanoi"),
    ("Thailand", "Bangkok"), ("Indonesia", "Jakarta"), ("Iran", "Tehran"), ("Iraq", "Baghdad"), ("Afghanistan", "Kabul"), ("Kenya", "Nairobi"),
    ("Ghana", "Accra"), ("Senegal", "Dakar"), ("Morocco", "Rabat"), ("Tunisia", "Tunis"), ("Algeria", "Algiers"), ("Chile", "Santiago"),
    ("Colombia", "Bogota"), ("Ecuador", "Quito"), ("Venezuela", "Caracas"), ("Hungary", "Budapest"), ("Bulgaria", "Sofia"), ("Romania", "Bucharest"),
    ("Serbia", "Belgrade"), ("Croatia", "Zagreb"), ("Ukraine", "Kiev"), ("Belarus", "Minsk"), ("Latvia", "Riga"), ("Lithuania", "Vilnius"),
    ("Estonia", "Tallinn"), ("Turkey", "Ankara"), ("Syria", "Damascus"), ("Jordan", "Amman"), ("Lebanon", "Beirut"), ("Qatar", "Doha"),
    ("Oman", "Muscat"), ("Nepal", "Kathmandu"), ("Pakistan", "Islamabad"), ("Bangladesh", "Dhaka"), ("Sweden", "Stockholm"), ("Denmark", "Copenhagen"),
    ("Libya", "Tripoli"), ("Angola", "Luanda"), ("Zambia", "Lusaka"), ("Uganda", "Kampala"),
)
COUNTRIES = tuple(dict(COUNTRIES).items())
NOUNS = ("key", "author", "doctor", "teacher", "pilot", "farmer", "driver", "painter", "student", "nurse", "lawyer", "singer", "player", "manager", "worker",
         "writer", "judge", "child", "guard", "owner", "dancer", "baker", "editor", "mayor", "tourist", "sailor", "soldier", "poet", "artist", "chef")
ATTRACTORS = ("cabinet", "window", "garden", "building", "river", "picture", "village", "bridge", "machine", "bottle", "road", "mountain", "ticket", "church", "market")
PREPS = ("of the", "near the", "behind the", "next to the", "beside the", "inside the")


def _plural(w: str) -> str:
    return w + "s" if w != "child" else "children"


def candidate_strings(task: str) -> List[str]:
    if task == "country_capital":
        return [f" {c}" for _, c in COUNTRIES]
    return [" is", " are"]


def _pair(task: str, pid: str, a: dict, b: dict) -> "st.CounterfactualPair":
    return st.CounterfactualPair(task, pid, a["prompt"], b["prompt"], a["target"], b["target"], int(a["state"]), int(b["state"]), meta=dict(a.get("meta", {})))


def generate_pairs(task: str, n: int, seed: int, exclude: Optional[Set[str]] = None, split: str = "train") -> List["st.CounterfactualPair"]:
    """Up to n pairs, unique and disjoint from `exclude` (prompts of earlier pools / few-shot lines)."""
    rng = random.Random(f"{task}:{seed}:{split}")
    exclude = set(exclude or ())
    out, seen = [], set()
    if task == "country_capital":
        n_c = len(COUNTRIES)
        idx = {"train": range(0, int(n_c * 0.7)), "test": range(int(n_c * 0.7), n_c)}.get(split, range(n_c))      # train and test use DISJOINT countries (a test country never appeared in a training pair)
        pool = list(itertools.permutations(idx, 2))
        rng.shuffle(pool)
        for i, j in pool:
            (ca, ka), (cb, kb) = COUNTRIES[i], COUNTRIES[j]
            pa, pb = f"The capital of {ca} is", f"The capital of {cb} is"
            if pa in exclude or pb in exclude or (pa, pb) in seen or ka == kb:
                continue
            seen.add((pa, pb))
            out.append(_pair(task, f"{task}-{split}-{len(out):05d}", dict(prompt=pa, target=f" {ka}", state=i), dict(prompt=pb, target=f" {kb}", state=j)))
            if len(out) >= n:
                break
        return out
    if task == "number_agreement":
        pool = list(itertools.product(range(len(NOUNS)), range(len(ATTRACTORS)), range(len(PREPS)), (0, 1)))
        rng.shuffle(pool)
        for ni, ai, pi, plural_att in pool:
            noun, att, prep = NOUNS[ni], ATTRACTORS[ai], PREPS[pi]
            att_s = _plural(att) if plural_att else att
            sg, pl = f"The {noun} {prep} {att_s}", f"The {_plural(noun)} {prep} {att_s}"
            if sg in exclude or pl in exclude or sg in seen:
                continue
            seen.add(sg)
            flip = rng.random() < 0.5                                         # which of the pair is A (the clean prompt): the singular or the plural one
            a, b = ((sg, " is", 0), (pl, " are", 1)) if not flip else ((pl, " are", 1), (sg, " is", 0))
            out.append(_pair(task, f"{task}-{split}-{len(out):05d}", dict(prompt=a[0], target=a[1], state=a[2], meta={"attractor_plural": plural_att}),
                             dict(prompt=b[0], target=b[1], state=b[2], meta={"attractor_plural": plural_att})))
            if len(out) >= n:
                break
        return out
    raise KeyError(task)


def build_candidates(task: str, tok, n_train: int = 300, n_test: int = 150, n_shots: int = 6, seed: int = 0, mult: int = 3) -> List[dict]:
    """Every tokenized candidate row (train then test, in order), the pilot schema: pair_id, task, split, rank, family, clean/corrupt prompt, targets, state ids,
    token ids, answer ids, first_diff, T, cand_ids, meta."""
    shots = generate_pairs(task, n_shots, seed + 77, split="shot")
    exclude = st.shot_prompts(shots)
    raw = {}
    for split, n, sd in (("train", n_train, seed), ("test", n_test, seed + 10_000)):
        raw[split] = generate_pairs(task, int(n * mult), sd, exclude=exclude, split=split)
        exclude |= st.shot_prompts(raw[split])
    rows = []
    for split in ("train", "test"):
        toks = st.tokenize_pairs(tok, st.apply_prefix(raw[split], shots), "auto")
        for rank, it in enumerate(toks):
            p = it.pair
            cands = [st.answer_token_id(tok, p.clean_prompt, c if p.clean_target_str.startswith(" ") else c.lstrip()) for c in candidate_strings(task)]
            rows.append({"pair_id": p.pair_id, "task": task, "split": split, "rank": rank, "family": "natural", "clean_prompt": p.clean_prompt,
                         "corrupt_prompt": p.corrupt_prompt, "clean_target": p.clean_target_str, "corrupt_target": p.corrupt_target_str,
                         "state_clean": int(p.clean_state_id), "state_corrupt": int(p.corrupt_state_id), "clean_ids": list(map(int, it.clean_ids)),
                         "corrupt_ids": list(map(int, it.corrupt_ids)), "ans_A": int(it.clean_ans), "ans_B": int(it.corrupt_ans), "first_diff": int(it.diff_pos),
                         "T": len(it.clean_ids), "cand_ids": [-1 if c is None else int(c) for c in cands], "meta": {k: v for k, v in p.meta.items() if k != "heur"}})
    return rows
