import json, sys, csv, io
from pathlib import Path
import numpy as np


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../11/environment.json").read_text())[
            "frozen_before_and_after"
        ]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1, dtype=int)
    assert a.shape == (1024, 7)
    assert np.isin(a[:, :5], range(3)).all() and np.isin(a[:, 5], range(5)).all()
    assert np.array_equal(a[:, 6], np.tile([0, 2], 512))
    pred = np.column_stack([a[:, :5], a[np.arange(1024), a[:, 5]]])
    pairs = (pred == a[:, 6, None]).reshape(128, 2, 2, 2, 6).all(3)
    idx = np.random.default_rng(7701).integers(128, size=(20000, 128))
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow("method first last total gained_vs_mean lost_vs_mean same_row".split())
    ci = {}
    baseline = pairs[..., 2]
    for i, k in enumerate(["14m", "31m", "mean", "self", "transfer", "gate"]):
        y = pairs[..., i]
        w.writerow(
            [
                k,
                *y.sum((0, 2)),
                y.sum(),
                (y & ~baseline).sum(),
                (~y & baseline).sum(),
                (pred[::2, i] == pred[1::2, i]).sum(),
            ]
        )
        if i < 5:
            d = pairs[..., 5].mean((1, 2)) - y.mean((1, 2))
            ci[k] = np.quantile(d[idx].mean(1), [0.005, 0.995]).tolist()
    out = dict(
        intervals=ci,
        passed=min(x[0] for x in ci.values()) > 0,
        novel_pairs=int((pairs[..., 5] & ~pairs[..., :2].any(-1)).sum()),
    )
    if "--save" in sys.argv:
        Path("results.csv").write_text(f.getvalue())
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert Path("results.csv").read_text() == f.getvalue()
    assert json.loads(Path("summary.json").read_text()) == out
    print(out)


if __name__ == "__main__":
    main()
