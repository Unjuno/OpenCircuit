import sys, json, csv, io, runpy
from pathlib import Path
import numpy as np


def paired(h, d):
    return h[np.arange(len(d)), d].reshape(2, -1, 2).all(2)


def main():
    h = np.loadtxt("audit.csv", delimiter=",", skiprows=641, dtype=int).astype(bool)
    d = {
        name: np.full(2048, i)
        for name, i in zip(["14m", "31m", "mean", "transfer"], [0, 1, 2, 4])
    }
    a = np.genfromtxt("choices.csv", delimiter=",", names=True, dtype=int)
    d.update({k: a[k] for k in a.dtype.names})
    cross = runpy.run_path("../50/run.py")
    val = next(cross["folds"](50))[2]
    y = np.loadtxt("../48/audit.csv", delimiter=",", skiprows=641, dtype=int)[:, :5]
    best = y.reshape(1024, 2, 5)[val].all(1).reshape(2, 128, 5).sum(1).argmax(1)
    assert np.array_equal(d["format"], np.repeat(best, 1024))
    for k in ["colon", "native", "mixed"]:
        assert np.isin(d[k], [0, 1, 2, 3 if k == "native" else 4]).all()
    hits = {k: paired(h, q) for k, q in d.items()}
    base = hits["format"]
    oracle = h[:, :4].any(1).reshape(2, 512, 2).all(2)
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "path colon equals pooled rescues harms transfer_queries requires_transfer".split()
    )
    intervals = {}
    draws = np.random.default_rng(5101).integers(512, size=(20000, 512), dtype=np.int16)
    for k, b in hits.items():
        w.writerow(
            [
                k,
                *b.sum(1),
                b.sum(),
                (b & ~base).sum(),
                (~b & base).sum(),
                (d[k] == 4).sum(),
                (b & ~oracle).sum(),
            ]
        )
        if k != "mixed":
            diff = (hits["mixed"].astype(int) - b).mean(0)
            intervals[k] = np.quantile(
                diff[draws].mean(1), [0.025 / 7, 1 - 0.025 / 7]
            ).tolist()
    assert len(intervals) == 7
    out = dict(intervals=intervals, passed=min(v[0] for v in intervals.values()) > 0)
    if "--save" in sys.argv:
        Path("results.csv").write_text(f.getvalue())
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert Path("results.csv").read_text() == f.getvalue()
    assert json.loads(Path("summary.json").read_text()) == out
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../11/environment.json").read_text())[
            "frozen_before_and_after"
        ]
    )
    print(out)


if __name__ == "__main__":
    main()
