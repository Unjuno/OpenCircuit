import numpy as np
from pathlib import Path
import json, sys


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../86/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", skiprows=1, delimiter=",", dtype=int)
    assert a.shape == (1024, 17) and np.array_equal(a[:, 16], np.tile([0, 2], 512))
    assert np.isin(a[:, :5], [0, 1]).all() and np.isin(a[:, 5:15], range(3)).all()
    flag, full, copy = np.split(a[:, :15], 3, axis=1)
    order = np.arange(1024)[:, None] % 8 < 4
    modes = np.stack(
        [full, copy, np.where(flag, full, copy), np.where(order, full, copy)], 1
    )
    hits = (modes == a[:, 16, None, None]).reshape(128, 2, 2, 2, 4, 5).all(3)
    self_hit = hits[..., 2, 3]
    idx = np.random.default_rng(9101).integers(128, size=(20000, 128))
    ci = {}
    for name, (i, j) in zip(
        ["full", "copy", "14m", "31m", "mean"], [(0, 3), (1, 3), (2, 0), (2, 1), (2, 2)]
    ):
        d = self_hit.mean((1, 2)) - hits[..., i, j].mean((1, 2))
        ci[name] = np.quantile(d[idx].mean(1), [0.005, 0.995]).tolist()
    out = dict(intervals=ci, passed=min(x[0] for x in ci.values()) > 0)
    csv = "method,full,copy,switch,order_rule,full_choices_first,full_choices_last\n"
    for j, name in enumerate(["14m", "31m", "mean", "self", "transfer"]):
        csv += (
            ",".join(
                map(
                    str,
                    [
                        name,
                        *hits[..., j].sum((0, 1, 2)),
                        *flag[:, j].reshape(128, 2, 4).sum((0, 2)),
                    ],
                )
            )
            + "\n"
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
