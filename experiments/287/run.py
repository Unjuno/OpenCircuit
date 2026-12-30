import numpy as np, json, sys
from pathlib import Path


def compare(p, y):
    h = (p == y[:, None]).all(2)
    oracle = h[:, 3:5].any(1)
    mix = h[:, 5]
    rescue = mix & ~oracle
    mosaic = (p[:, 3:5] == y[:, None]).any(1).all(1)
    return np.column_stack(
        [
            mix,
            oracle,
            rescue,
            oracle & ~mix,
            rescue & ~h[:, :3].any(1),
            rescue & mosaic,
            h[:, 6:8].any(1),
            mix & ~h[:, 6:8].any(1),
        ]
    )


def load():
    root = Path("../286")
    y = np.loadtxt(root / "tables.csv", delimiter=",", dtype=int)[:, 32:]
    p = np.loadtxt(root / "generated.csv", delimiter=",", dtype=int).reshape(400, 9, 3)
    return compare(p, y)
