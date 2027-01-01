"""Minimal-pair prompts. Each generator returns (prompt A, prompt B, answer A, answer B): the prompts differ in one variable, at one position."""
import random

import torch

NAMES = "Nina Anil Paul James Mary John Anna Peter Laura David Emma Mark Sara Tom Lisa Kevin Alice Brian Diana Eric".split()
CITIES = "London Mumbai Prague Paris Berlin Madrid Rome Tokyo Cairo Oslo Dublin Vienna Athens Lisbon Moscow Boston Chicago Sydney Toronto Seattle".split()
FOODS = "pasta rice bread soup pizza salad cheese fish chicken cake fruit corn beans eggs honey sushi curry steak bacon toast".split()
OBJECTS = "bell lamp book cup key ball coin ring shoe hat pen box clock spoon plate bag rope drum doll flag".split()
BOXES = "B C D F G H J K L M N P R S T V".split()
PLACES = "school park store office beach library station market hospital garden".split()
GIFTS = "gift book drink ring letter ball snack flower hat key".split()



def recall(rng, values, stem):
    """X's home is in C, with distractors; the queried value differs between A and B."""
    lines = []
    for _ in range(5):
        a, b = rng.sample(NAMES, 2); u, v = rng.sample(values, 2); q, w = rng.choice([(a, u), (b, v)])
        lines.append(f"{stem.format(a)} {u}. {stem.format(b)} {v}. {stem.format(q)} {w}.")
    a, b = rng.sample(NAMES, 2); d, x, y = rng.sample(values, 3)
    if rng.random() < .5:
        t = lambda z: f"{stem.format(a)} {d}. {stem.format(b)} {z}. {stem.format(b)}"
    else:
        t = lambda z: f"{stem.format(b)} {z}. {stem.format(a)} {d}. {stem.format(b)}"
    return "\n".join(lines + [t(x)]), "\n".join(lines + [t(y)]), " " + x, " " + y


def tracking(rng):
    lines = []
    for _ in range(5):
        o, p = rng.sample(OBJECTS, 2); u, v = rng.sample(BOXES, 2); q, w = rng.choice([(o, u), (p, v)])
        lines.append(f"The {o} goes to box {u}. The {p} goes to box {v}. The {q} is in box {w}.")
    o, p = rng.sample(OBJECTS, 2); d, x, y = rng.sample(BOXES, 3)
    t = lambda z: f"The {o} goes to box {d}. The {p} goes to box {z}. The {p} is in box"
    return "\n".join(lines + [t(x)]), "\n".join(lines + [t(y)]), " " + x, " " + y


def switch(rng):
    lines = []
    for _ in range(5):
        o, p = rng.sample(OBJECTS, 2); u, v = rng.choice(["on", "off"]), rng.choice(["on", "off"]); q, w = rng.choice([(o, u), (p, v)])
        lines.append(f"The {o} is turned {u}. The {p} is turned {v}. So the {q} is {w}.")
    o, p = rng.sample(OBJECTS, 2); d = rng.choice(["on", "off"]); x, y = rng.sample(["on", "off"], 2)
    t = lambda z: f"The {o} is turned {d}. The {p} is turned {z}. So the {p} is"
    return "\n".join(lines + [t(x)]), "\n".join(lines + [t(y)]), " " + x, " " + y


def ioi(rng):
    def line(a, b, s, end=True):
        r = b if s == a else a
        return f"When {a} and {b} went to the {rng_place}, {s} gave a {rng_gift} to" + (f" {r}." if end else "")
    lines = []
    for _ in range(3):
        rng_place, rng_gift = rng.choice(PLACES), rng.choice(GIFTS); a, b = rng.sample(NAMES, 2); lines.append(line(a, b, rng.choice([a, b])))
    rng_place, rng_gift = rng.choice(PLACES), rng.choice(GIFTS); a, b = rng.sample(NAMES, 2)
    return "\n".join(lines + [line(a, b, b, False)]), "\n".join(lines + [line(a, b, a, False)]), " " + a, " " + b


TASKS = {
    "people_cities": lambda r: recall(r, CITIES, "{}'s home is in"),
    "people_foods": lambda r: recall(r, FOODS, "{}'s favorite food is"),
    "entity_track": tracking,
    "switch_state": switch,
    "ioi_control": ioi,
}


def make_pairs(model, task, n, seed=0, batch_size=16):
    """Pairs of equal token length with single-token answers that the model answers correctly on both sides."""
    rng, out, seen, tried = random.Random(seed), [], set(), 0
    ids = lambda s, **k: model.tok(s, **k)["input_ids"]
    while len(out) < n and tried < 40 * n + 400:
        cand = []
        while len(cand) < batch_size and tried <= 40 * n + 400:
            a, b, x, y = TASKS[task](rng); tried += 1
            ia, ib, xa, yb = ids(a), ids(b), ids(x, add_special_tokens=False), ids(y, add_special_tokens=False)
            if len(ia) != len(ib) or len(xa) != 1 or len(yb) != 1 or (a, b) in seen:
                continue
            diff = [i for i, (u, v) in enumerate(zip(ia, ib)) if u != v]
            if diff:
                seen.add((a, b)); cand.append(dict(A=ia, B=ib, a=xa[0], b=yb[0], first=diff[0]))
        if not cand:
            break
        with torch.no_grad():
            pa = model.run([c["A"] for c in cand]).argmax(-1).tolist(); pb = model.run([c["B"] for c in cand]).argmax(-1).tolist()
        out += [c for c, u, v in zip(cand, pa, pb) if u == c["a"] and v == c["b"]]
    return out[:n], tried
