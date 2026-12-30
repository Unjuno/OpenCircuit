import json, sys
from pathlib import Path
import numpy as np


def metrics(gold, p, x):
    assert gold.shape == p.shape == x.shape
    hit = p == gold
    distinct = np.array([len(set(row)) for row in p])
    return [
        hit.all(1).sum(),
        (distinct == 3).sum(),
        (distinct == 1).sum(),
        ((distinct == 1) & ~hit.any(1)).sum(),
        (p == x).all(1).sum(),
    ]


def load():
    root = Path("../259")
    decode = {
        tuple(a): s
        for a, s in json.loads((root / "SmolLM2-135M-Instruct.json").read_text())
    }
    arr = np.vstack(
        [
            np.loadtxt(root / (op + ".csv"), delimiter=",", dtype=int)
            for op in ("sort", "reverse")
        ]
    ).reshape(180, 6, 9)
    strings = np.array([[decode[tuple(row)] for row in r] for r in arr])
    gold = strings[:, 0].reshape(2, 30, 3)
    # Each reversal target uniquely determines its input.
    inputs = np.array([str(json.loads(y)[::-1]) for y in gold[1].flatten()]).reshape(
        30, 3
    )
    assert all(len(set(r)) == 3 for r in inputs)
    assert all(len(set(r)) == 1 for r in gold[0])
    return gold, strings[:, 1:].reshape(2, 30, 3, 5), inputs
