import numpy as np, json, sys
from pathlib import Path


def copy_rule(prompt, first):
    return (prompt == first[:, None]).any(1)


def load():
    root = Path("../297")
    x = np.loadtxt(root / "tables.csv", delimiter=",", dtype=int)
    p = np.loadtxt(root / "generated.csv", delimiter=",", dtype=int).reshape(
        len(x), 10, 4
    )
    a, b = np.loadtxt(root / "scores.csv", delimiter=",").T
    h = (p == x[:, None, 12:]).all(2)
    return copy_rule(x[:, :12], p[:, 0, 0]), a > b, h[:, 5], h[:, 8]
