import json, sys
from pathlib import Path
import numpy as np


def audit(h, c):
    idx = np.arange(len(h))
    fixed = h[idx, np.where(idx < len(h) // 2, 4, 3)]
    chosen = h[idx, c]
    absent = ~h[:, :3].any(1)
    return np.column_stack(
        [fixed, chosen, absent & chosen, absent & h.any(1) & ~chosen]
    )


def run():
    root = Path("../257")
    decode = {
        tuple(t): s
        for t, s in json.loads((root / "SmolLM2-135M-Instruct.json").read_text())
    }
    rows = np.vstack(
        [
            np.loadtxt(root / (k + ".csv"), delimiter=",", dtype=int)
            for k in ["sort", "reverse"]
        ]
    ).reshape(128, 6, 12)
    strings = np.array([[decode[tuple(a)] for a in row] for row in rows])
    choice = np.loadtxt(root / "choices.csv", delimiter=",", dtype=int)[:, 1]
    return audit(strings[:, 1:] == strings[:, :1], choice)
