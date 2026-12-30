from pathlib import Path
import json
import numpy as np


def effect(t, d):
    def avg(x):
        return np.stack([x[..., 0].mean(-1), x[..., 1:].mean((-1, -2))], axis=-1)

    return avg(t * d) - avg(t) * avg(d)


def run():
    cfg = json.loads(Path("config.yaml").read_text())
    m = json.loads(Path("../220/gates.json").read_text())["models"][0]
    f = np.loadtxt("../220/features.csv", delimiter=",")[128:]
    x = np.loadtxt("../220/transfer.csv", delimiter=",")
    p = (x[:, :4] == x[:, 6:10]).all(1)
    a = p & (x[:, 4:6] == x[:, 10:12]).all(1)
    b = p & (x[:, 4:6] == x[:, 12:14]).all(1)
    score = (f[:, 1:9] @ m["weights"] + m["bias"]).reshape(-1, 4)
    t = score >= 0
    d = (b.astype(int) - a).reshape(-1, 4)
    n = cfg["tables"]
    assert len(t) == n
    rng = np.random.default_rng(cfg["seed"])
    sims = []
    for start in range(0, cfg["draws"], 250):
        idx = rng.integers(n, size=(min(250, cfg["draws"] - start), n))
        sims.extend(effect(t[idx], d[idx]).mean(1))
    return score, d, effect(t, d), np.quantile(sims, [0.025, 0.975])
