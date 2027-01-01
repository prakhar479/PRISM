"""Two natural-sentence tasks: country-capital and subject-verb number agreement. Train and test pools are disjoint, and
for country-capital they use different countries. Every prompt starts with the same six solved examples."""
import itertools
import random

import torch

COUNTRIES = (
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
ALL_COUNTRIES = COUNTRIES = tuple(dict(COUNTRIES).items())
NOUNS = ("key", "author", "doctor", "teacher", "pilot", "farmer", "driver", "painter", "student", "nurse", "lawyer", "singer", "player", "manager", "worker",
         "writer", "judge", "child", "guard", "owner", "dancer", "baker", "editor", "mayor", "tourist", "sailor", "soldier", "poet", "artist", "chef")
ATTRACTORS = ("cabinet", "window", "garden", "building", "river", "picture", "village", "bridge", "machine", "bottle", "road", "mountain", "ticket", "church", "market")
PREPS = ("of the", "near the", "behind the", "next to the", "beside the", "inside the")


def _plural(w: str) -> str:
    return w + "s" if w != "child" else "children"


def _plural(w):
    return w + "s" if w != "child" else "children"


def generate(task, n, seed, exclude, split):
    """Up to n tuples (prompt A, prompt B, answer A, answer B)."""
    rng, out, seen = random.Random(f"{task}:{seed}:{split}"), [], set()
    if task == "country_capital":
        k = len(COUNTRIES)
        idx = {"train": range(0, int(k * 0.7)), "test": range(int(k * 0.7), k)}.get(split, range(k))
        pool = list(itertools.permutations(idx, 2)); rng.shuffle(pool)
        for i, j in pool:
            (ca, ka), (cb, kb) = COUNTRIES[i], COUNTRIES[j]
            pa, pb = f"The capital of {ca} is", f"The capital of {cb} is"
            if pa in exclude or pb in exclude or (pa, pb) in seen or ka == kb:
                continue
            seen.add((pa, pb)); out.append((pa, pb, f" {ka}", f" {kb}"))
            if len(out) >= n:
                break
        return out
    pool = list(itertools.product(range(len(NOUNS)), range(len(ATTRACTORS)), range(len(PREPS)), (0, 1))); rng.shuffle(pool)
    for ni, ai, pi, plural_att in pool:
        noun, att = NOUNS[ni], ATTRACTORS[ai]
        att = _plural(att) if plural_att else att
        sg, pl = f"The {noun} {PREPS[pi]} {att}", f"The {_plural(noun)} {PREPS[pi]} {att}"
        if sg in exclude or pl in exclude or sg in seen:
            continue
        seen.add(sg)
        out.append((sg, pl, " is", " are") if not rng.random() < 0.5 else (pl, sg, " are", " is"))
        if len(out) >= n:
            break
    return out


def _tokenize(tok, prefix, item):
    """Token ids of both prompts (equal length) and of both single-token answers; None if that is impossible."""
    a, b, x, y = item
    for space_in_prompt in (False, True):                       # some tokenizers split " 3" into a space and "3"
        pa, pb, ta, tb = prefix + a, prefix + b, x, y
        if space_in_prompt:
            pa, pb, ta, tb = pa + " ", pb + " ", x.lstrip(), y.lstrip()
        ia, ib = tok.encode(pa), tok.encode(pb)
        if len(ia) != len(ib):
            continue
        fa, fb = tok.encode(pa + ta), tok.encode(pb + tb)
        if len(fa) != len(ia) + 1 or len(fb) != len(ib) + 1 or fa[:-1] != ia or fb[:-1] != ib or fa[-1] == fb[-1]:
            continue
        first = next((i for i, (u, v) in enumerate(zip(ia, ib)) if u != v), len(ia) - 1)
        return dict(A=list(ia), B=list(ib), a=fa[-1], b=fb[-1], first=first)


def natural_pairs(model, task, n_train=300, n_test=150, batch_size=16, n_shots=6, seed=0):
    """(train, test) pairs that the model answers correctly on both prompts."""
    global COUNTRIES
    if task == "country_capital":                                 # keep countries whose capital is one token
        keep = [(c, k) for c, k in ALL_COUNTRIES if len(model.tok.encode(f"The capital of {c} is {k}")) == len(model.tok.encode(f"The capital of {c} is")) + 1]
        random.Random(0).shuffle(keep)
        COUNTRIES = tuple(keep) if len(keep) >= 20 else ALL_COUNTRIES
    shots = generate(task, n_shots, seed + 77, set(), "shot")
    prefix = "".join(f"{a}{x}\n" for a, _, x, _ in shots)
    seen = {p for s in shots for p in s[:2]}
    out = []
    for split, want, sd in (("train", n_train, seed), ("test", n_test, seed + 10_000)):
        raw = generate(task, int(want * 3), sd, seen, split)
        seen |= {p for s in raw for p in s[:2]}
        cand = [t for t in (_tokenize(model.tok, prefix, s) for s in raw) if t]
        got = []
        for i in range(0, len(cand), batch_size):
            if len(got) >= want:
                break
            P = cand[i:i + batch_size]
            with torch.no_grad():
                pa = model.run([p["A"] for p in P]).argmax(-1).tolist(); pb = model.run([p["B"] for p in P]).argmax(-1).tolist()
            got += [p for p, u, v in zip(P, pa, pb) if u == p["a"] and v == p["b"]]
        out.append(got[:want])
    return out[0], out[1]
