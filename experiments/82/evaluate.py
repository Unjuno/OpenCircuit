import json, sys
from pathlib import Path
import numpy as np


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../77/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1, dtype=int)
    assert a.shape == (2048, 9) and np.isin(a[:, 7], range(5)).all()
    assert (
        np.array_equal(a[:, 8], np.tile([0, 2], 1024))
        and np.isin(a[:, :7], range(3)).all()
    )
    pred = np.column_stack([a[:, :7], a[np.arange(2048), a[:, 7]]])
    pairs = (pred == a[:, 8, None]).reshape(256, 2, 2, 2, 8).all(3)
    y = pairs[..., 3]
    idx = np.random.default_rng(8201).integers(256, size=(20000, 256))
    ci = {}
    csv = "method,first,last,total,self_wins,self_losses\n"
    for j, k in enumerate(
        ["14m", "31m", "mean", "self", "transfer", "scale", "neighbor", "gate"]
    ):
        b = pairs[..., j]
        csv += f"{k},{b[:, 0].sum()},{b[:, 1].sum()},{b.sum()},{(y & ~b).sum()},{(~y & b).sum()}\n"
        if j not in (3, 4):
            d = y.mean((1, 2)) - b.mean((1, 2))
            ci[k] = np.quantile(d[idx].mean(1), [0.025 / 6, 1 - 0.025 / 6]).tolist()
    out = dict(intervals=ci, passed=min(v[0] for v in ci.values()) > 0)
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
