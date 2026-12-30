import json, sys
from pathlib import Path
import numpy as np


def pairs(a):
    assert a.shape == (1024, 17)
    assert np.array_equal(a[:, 16], np.tile([0, 2], 512))
    assert np.isin(a[:, :5], range(-1, 3)).all()
    assert np.isin(a[:, 5:15], range(3)).all() and np.isin(a[:, 15], range(5)).all()
    v = a[:, :15].reshape(1024, 3, 5)
    chosen = v[np.arange(1024), :, a[:, 15]]
    hit = np.concatenate([v, chosen[:, :, None]], 2) == a[:, 16, None, None]
    return hit.reshape(128, 2, 2, 2, 3, 6).all(3)


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../77/environment.json").read_text())["frozen"]
    )
    y = pairs(np.loadtxt("audit.csv", delimiter=",", skiprows=1, dtype=int))
    idx = np.random.default_rng(8601).integers(128, size=(20000, 128))
    csv = "mode,method,modifier_first,modifier_last,total,self_wins,self_losses\n"
    effects = {}
    for i, mode in enumerate(["greedy", "rank", "first"]):
        s = y[..., i, 3]
        for j, k in enumerate(["14m", "31m", "mean", "self", "transfer", "gate"]):
            b = y[..., i, j]
            csv += f"{mode},{k},{b[:, 0].sum()},{b[:, 1].sum()},{b.sum()},{(s & ~b).sum()},{(~s & b).sum()}\n"
            if i < 2 and j < 3:
                effects[mode + "_" + k] = s.mean((1, 2)) - b.mean((1, 2))
    effects["interaction"] = effects["rank_14m"] - effects["greedy_14m"]
    ci = {
        k: np.quantile(d[idx].mean(1), [0.025 / 7, 1 - 0.025 / 7]).tolist()
        for k, d in effects.items()
    }
    out = dict(
        intervals=ci,
        generalizes=all(v[0] > 0 for k, v in ci.items() if k != "interaction"),
        ranking_dependence=ci["interaction"][0] > 0,
    )
    if "--save" in sys.argv:
        Path("results.csv").write_text(csv)
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert (
        json.loads(Path("summary.json").read_text()) == out
        and Path("results.csv").read_text() == csv
    )
    print(out, csv)


if __name__ == "__main__":
    main()
