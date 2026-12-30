from pathlib import Path
import json, numpy as np


def ids(i):
    c = json.loads(Path("config.yaml").read_text())
    return (
        [[]]
        + [[8 * c["layers"][i] + j] for j in range(8)]
        + [c[k][i] for k in ("selected", "draw")]
    )


def masks(i):
    c = json.loads(Path("config.yaml").read_text())
    out = np.ones((11, 48))
    for row, heads in zip(out, ids(i)):
        row[heads] = c["scale"]
    return out.reshape(-1, 6, 8)
