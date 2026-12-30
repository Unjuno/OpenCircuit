from pathlib import Path
import json, numpy as np


def prior():
    cfg = json.loads(Path("../229/config.yaml").read_text())
    rng = np.random.default_rng(cfg["seed"])
    demos = cfg["demonstrations"]
    prefix = "".join(f"{a} + {b} = {a + b}\n" for a, b in demos)
    for carry in (False, True):
        bank = [
            (a, b)
            for a in range(10, 50)
            for b in range(a, 100 - a)
            if (a % 10 + b % 10 >= 10) == carry
            and [a, b] not in demos
            and [b, a] not in demos
        ]
        for i in rng.choice(len(bank), cfg["per_stratum"], replace=False):
            a, b = bank[i]
            if rng.integers(2):
                a, b = b, a
            yield prefix + f"{a} + {b} =", f" {a + b}", carry


def key(q):
    a, b = q.splitlines()[-1].split()[::2][:2]
    return tuple(sorted((int(a), int(b))))


def examples(split):
    cfg = json.loads(Path("../230/config.yaml").read_text())
    prev = list(prior())
    seen = {key(q) for q, y, c in prev}
    prefix = prev[0][0].rsplit("\n", 1)[0] + "\n"
    seen.update(key(q) for q in prefix.splitlines())
    rng = np.random.default_rng(cfg["seed"])
    n = cfg["train"]
    for carry in (False, True):
        bank = [
            (a, b)
            for a in range(10, 50)
            for b in range(a, 100 - a)
            if (a % 10 + b % 10 >= 10) == carry and (a, b) not in seen
        ]
        for j, i in enumerate(rng.choice(len(bank), n + cfg["val"], replace=False)):
            a, b = bank[i]
            if rng.integers(2):
                a, b = b, a
            if (j < n) == (split == "train"):
                yield prefix + f"{a} + {b} =", f" {a + b}", carry


def fresh():
    cfg = json.loads(Path("../236/config.yaml").read_text())
    rng = np.random.default_rng(cfg["seed"])
    prev = list(prior()) + list(examples("train")) + list(examples("val"))
    seen = {key(q) for q, y, c in prev}
    prefix = prev[0][0].rsplit("\n", 1)[0] + "\n"
    seen.update(key(q) for q in prefix.splitlines())
    for carry in [False, True]:
        bank = [
            (a, b)
            for a in range(10, 50)
            for b in range(a, 100 - a)
            if (a % 10 + b % 10 >= 10) == carry and (a, b) not in seen
        ]
        for i in rng.choice(len(bank), cfg["per_stratum"], replace=False):
            a, b = bank[i]
            if rng.integers(2):
                a, b = b, a
            yield prefix + f"{a} + {b} =", f" {a + b}", carry


def varied():
    cfg = json.loads(Path("../239/config.yaml").read_text())
    taken = {
        key(q)
        for group in [prior(), examples("train"), examples("val"), fresh()]
        for q, y, c in group
    }
    taken.update(key(s) for s in next(prior())[0].splitlines()[:-1])
    for j in range(cfg["blocks"]):
        rng = np.random.default_rng(cfg["seed"] + j)
        demos = []
        queries = []
        for c in (False, True):
            bank = [
                (a, b)
                for a in range(10, 50)
                for b in range(a, 100 - a)
                if (a % 10 + b % 10 >= 10) == c and (a, b) not in taken
            ]
            for i, k in enumerate(
                rng.choice(len(bank), cfg["per_stratum"] + 2, replace=False)
            ):
                a, b = bank[k]
                taken.add((a, b))
                if rng.integers(2):
                    a, b = b, a
                q = f"{a} + {b} ="
                y = f" {a + b}"
                if i < 2:
                    demos.append(q + y + "\n")
                else:
                    queries.append((q, y, c))
        rng.shuffle(demos)
        for q, y, c in queries:
            yield "".join(demos) + q, y, c


def crossed():
    train = list(examples("train"))
    for q, _, _ in list(varied())[::16]:
        prefix = q.rsplit("\n", 1)[0] + "\n"
        for operand, y, c in train[:16] + train[48:64]:
            yield prefix + operand.splitlines()[-1], y, c
