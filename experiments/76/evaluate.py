import json, sys, csv, io
from pathlib import Path
import numpy as np


def changes(query, pairs):
    return [
        query[:, 1].mean((1, 2)) - query[:, 0].mean((1, 2)),
        pairs[:, 1].mean(1) - pairs[:, 0].mean(1),
    ]


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../11/environment.json").read_text())[
            "frozen_before_and_after"
        ]
    )
    a = np.loadtxt("audit.csv", skiprows=1, delimiter=",", dtype=int)
    assert a.shape == (1024, 12) and np.isin(a[:, 5], range(5)).all()
    assert np.array_equal(a[:, 8], a[np.arange(1024), a[:, 5]])
    assert (np.diff(a[:, 6:9], axis=1) <= 0).all()
    pairs = a[:, [0, 1, 2, 3, 4, 8]].reshape(128, 2, 2, 2, 6).all(3)
    prefix = a[:, 6:9].reshape(128, 2, 2, 2, 3)
    idx = np.random.default_rng(7601).integers(128, size=(20000, 128))
    ci = {}
    for k, d in zip(
        ["first", "paired"], changes(prefix[:, :, :, :, 0], pairs[:, :, :, 5])
    ):
        ci[k] = np.quantile(d[idx].mean(1), [0.0125, 0.9875]).tolist()
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "order method colon equals pooled gains_vs_first losses_vs_first".split()
    )
    out = {}
    for i, order in enumerate(["modifier_first", "modifier_last"]):
        out[order] = prefix[:, i].sum((0, 1, 2)).tolist()
        for j, k in enumerate(["14m", "31m", "mean", "self", "transfer", "gate"]):
            b = pairs[:, 0, :, j]
            y = pairs[:, i, :, j]
            w.writerow([order, k, *y.sum(0), y.sum(), (y & ~b).sum(), (~y & b).sum()])
    out.update(intervals=ci, passed=min(v[0] for v in ci.values()) > 0)
    if "--save" in sys.argv:
        Path("results.csv").write_text(f.getvalue())
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert Path("results.csv").read_text() == f.getvalue()
    assert json.loads(Path("summary.json").read_text()) == out
    print(out)


if __name__ == "__main__":
    main()
