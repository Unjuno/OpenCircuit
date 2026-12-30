import itertools, json
from pathlib import Path
import numpy as np


def train_triples():
    cfg = json.loads(Path("../245/config.yaml").read_text())
    rng = np.random.default_rng(cfg["seed"])
    bank = [
        r
        for r in itertools.combinations(range(10), 3)
        if list(r) != sorted(cfg["demo"])
    ]
    return [
        rng.permutation(bank[i]).tolist()
        for i in rng.choice(len(bank), cfg["n"], replace=False)
    ]


def examples(op):
    def render(a):
        if op == "sort":
            return f">>> sorted({a})\n", str(sorted(a))
        assert op == "reverse"
        return f">>> {a}[::-1]\n", str(a[::-1])

    prefix = (
        "".join(render(json.loads(Path("../245/config.yaml").read_text())["demo"]))
        + "\n"
    )
    for row in triples():
        q, y = render(row)
        yield prefix + q, y


def triples():
    cfg = json.loads(Path("config.yaml").read_text())
    rng = np.random.default_rng(cfg["seed"])
    available = (
        set(itertools.combinations(range(10), 3))
        - {tuple(sorted(r)) for r in train_triples()}
        - {(2, 4, 7)}
    )
    return [rng.permutation(r).tolist() for r in sorted(available)]
