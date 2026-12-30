from pathlib import Path
import numpy as np
import json, sys


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../77/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1, dtype=int)
    assert a.shape == (1152, 7) and np.isin(a[:, 5], range(5)).all()
    assert np.isin(a[:, :5], range(3)).all() and np.array_equal(
        a[:, 6], np.tile(np.arange(3), 384)
    )
    pred = np.column_stack([a[:, :5], a[np.arange(len(a)), a[:, 5]]]).reshape(
        64, 2, 3, 3, 6
    )
    hit = pred == np.arange(3)[:, None]
    robust = hit.all(3)
    stuck = (pred == pred[:, :, :, :1]).all(3)
    csv = "method,first,middle,last,robust,fixed_position,all9_colon,all9_equals\n"
    names = ["14m", "31m", "mean", "self", "transfer", "gate"]
    for j, name in enumerate(names):
        r = robust[..., j]
        csv += (
            ",".join(
                map(
                    str,
                    [
                        name,
                        *hit[..., j].sum((0, 1, 2)),
                        r.sum(),
                        stuck[..., j].sum(),
                        *r.all(2).sum(0),
                    ],
                )
            )
            + "\n"
        )
    idx = np.random.default_rng(8401).integers(64, size=(20000, 64))
    ci = {}
    for j, name in enumerate(names[:3] + ["middle_vs_14m"]):
        v = robust if j < 3 else hit[:, :, :, 1]
        d = v[..., 3].mean((1, 2)) - v[..., j % 3].mean((1, 2))
        ci[name] = np.quantile(d[idx].mean(1), [0.00625, 0.99375]).tolist()
    out = dict(intervals=ci, passed=min(x[0] for x in ci.values()) > 0)
    if "--save" in sys.argv:
        Path("results.csv").write_text(csv)
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert (
        Path("results.csv").read_text() == csv
        and json.loads(Path("summary.json").read_text()) == out
    )
    print(out, csv)


if __name__ == "__main__":
    main()
