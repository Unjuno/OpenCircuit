import json, sys
from pathlib import Path
import numpy as np


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"][0]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1, dtype=int)
    assert a.shape == (512, 5) and np.isin(a, range(3)).all()
    assert np.array_equal(a[:, 4], np.tile([0, 2], 256))
    pairs = (a[:, :4] == a[:, 4, None]).reshape(64, 2, 2, 2, 4).all(3)
    y = pairs[..., 2]
    idx = np.random.default_rng(8501).integers(64, size=(20000, 64))
    ci = {}
    csv = "method,first,last,total,self_wins,self_losses\n"
    for j, k in enumerate(["base", "scale", "self", "neighbor"]):
        b = pairs[..., j]
        csv += f"{k},{b[:, 0].sum()},{b[:, 1].sum()},{b.sum()},{(y & ~b).sum()},{(~y & b).sum()}\n"
        if j != 2:
            d = y.mean((1, 2)) - b.mean((1, 2))
            ci[k] = np.quantile(d[idx].mean(1), [0.025 / 3, 1 - 0.025 / 3]).tolist()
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
