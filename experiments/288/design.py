import numpy as np, json
from pathlib import Path


def masks(i):
    c = json.loads(Path("config.yaml").read_text())
    n = c["heads"] * c["layers"]
    z = np.ones((n + 1, n))
    z[1:] += np.eye(n) * (c["probe"] - 1)
    return z.reshape(-1, c["layers"], c["heads"])
