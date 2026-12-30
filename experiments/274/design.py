from pathlib import Path
import json, numpy as np


def actions():
    c = json.loads(Path("config.yaml").read_text())
    stats = json.loads(Path("../268/summary.json").read_text())
    z = np.ones((3 + c["draws"], 2, 6, 8))
    g = c["gain"]
    z[2] += 2 * g / 48
    for j, n in enumerate(("31", "70")):
        ids = stats[n]["heads"]
        layer = ids[0] // 8
        assert ids[1] // 8 == layer
        z[1, j, layer, np.array(ids) % 8] += g
        for k in range(c["draws"]):
            rng = np.random.default_rng([c["seed"] + k, j])
            z[3 + k, j, layer, rng.choice(8, 2, replace=False)] += g
    return z
