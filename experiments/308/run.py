import json, numpy as np, sys
from pathlib import Path


def read(n):
    root = Path("../" + str(n))
    d = {tuple(k): s for k, s in json.loads((root / "decoded.json").read_text())}
    x = np.loadtxt(root / "generated.csv", delimiter=",", dtype=int).reshape(
        64, -1, 7 if n == 306 else 3
    )
    return np.array([[d[tuple(v)] for v in r] for r in x])


def compare(a, b):
    np.testing.assert_equal(a[:, 0], b[:, 0])
    x = (a[:, 1:] == a[:, :1]).any(1)
    y = (b[:, 1:] == b[:, :1]).any(1)
    agree = (a[:, 1:, None] == b[:, None, 1:]).any((1, 2))
    return np.column_stack([x, y, x & ~y, y & ~x, x | y, agree, agree & ~(x & y)])
