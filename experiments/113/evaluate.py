from pathlib import Path
import numpy as np
import json, sys


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1, dtype=int)
    assert (
        a.shape == (360, 7)
        and np.isin(a[:, 6], range(4, 9)).all()
        and np.isin(a[:, :6], [0, 1]).all()
    )
    x = a[:, :6].astype(bool)
    assert (
        np.array_equal(x[:, 0] | x[:, 1], x[:, 4])
        and not (x[:, 3] & ~x[:, 4]).any()
        and not (x[:, 0] & ~x[:, 5]).any()
    )
    hits = x.reshape(8, 15, 3, 6).all(2)
    idx = np.random.default_rng(11301).integers(8, size=(20000, 8))
    names = ["base", "instruct", "mix", "alternate", "union", "eight"]
    ci = {}
    for i, j in [(3, 0), (3, 1), (3, 2), (4, 5)]:
        d = hits[:, :, i].mean(1) - hits[:, :, j].mean(1)
        ci[names[j]] = np.quantile(d[idx].mean(1), [0.00625, 0.99375]).tolist()
    out = dict(
        intervals=ci,
        alternating=all(ci[k][0] > 0 for k in names[:3]),
        union=ci["eight"][0] > 0,
        mean_union_size=float(a[:, 6].mean()),
    )
    csv = "method,tokens,suffixes,gained_vs_base4,lost_vs_base4\n"
    b = hits[:, :, 0]
    for i, k in enumerate(names):
        y = hits[:, :, i]
        csv += f"{k},{x[:, i].sum()},{y.sum()},{(y & ~b).sum()},{(~y & b).sum()}\n"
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
