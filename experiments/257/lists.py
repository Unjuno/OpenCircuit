import itertools, json
from pathlib import Path
import numpy as np


def sample(cfg, exclude):
    rng = np.random.default_rng(cfg["seed"])
    bank = [
        r
        for r in itertools.combinations(range(10), 4)
        if list(r) != sorted(cfg["demo"]) and r not in exclude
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

    prefix = "".join(render(json.loads(Path("config.yaml").read_text())["demo"])) + "\n"
    for row in quads():
        q, y = render(row)
        yield prefix + q, y


def reserved():
    return {
        tuple(sorted(r))
        for r in sample(json.loads(Path("../252/config.yaml").read_text()), set())
    }


def quads():
    return sample(json.loads(Path("config.yaml").read_text()), reserved())
