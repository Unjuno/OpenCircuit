import itertools, json
from pathlib import Path
import numpy as np


def groups():
    cfg = json.loads(Path("config.yaml").read_text())
    bank = [
        r
        for r in itertools.combinations_with_replacement(range(10), 3)
        if len(set(r)) == 2
    ]
    np.random.default_rng(cfg["seed"]).shuffle(bank)
    return bank


def triples():
    cfg = json.loads(Path("config.yaml").read_text())
    start = cfg["start"]
    return [
        list(p)
        for r in groups()[start : start + cfg["n"]]
        for p in sorted(set(itertools.permutations(r)))
    ]


def examples(op):
    def render(a):
        if op == "sort":
            return f">>> sorted({a})\n", str(sorted(a))
        assert op == "reverse"
        return f">>> {a}[::-1]\n", str(a[::-1])

    prefix = "".join(render(json.loads(Path("config.yaml").read_text())["demo"])) + "\n"
    for row in triples():
        q, y = render(row)
        yield prefix + q, y
