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
    cfg = json.loads(Path("config.yaml").read_text())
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
