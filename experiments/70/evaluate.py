from pathlib import Path
import json, io, sys, csv
import numpy as np


def ceiling(h):
    return h.any(-1).reshape(-1, 2).all(-1)


def main():
    expected = json.loads(Path("../11/environment.json").read_text())[
        "frozen_before_and_after"
    ]
    expected.append(json.loads(Path("../14/environment.json").read_text())["frozen"][0])
    assert json.loads(Path("environment.json").read_text())["frozen"] == expected
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1)
    assert (
        a.shape == (1024, 16)
        and np.isfinite(a).all()
        and np.isin(a[:, :8], [0, 1]).all()
    )
    h = a[:, :8].astype(bool)
    y = h.reshape(128, 4, 2, 8).all(2)
    base = y[:, :, 2]
    old = ceiling(h[:, :7])
    full = ceiling(h)
    idx = np.random.default_rng(7001).integers(128, size=(20000, 128))
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "path colon_comma equals_newline colon_newline equals_comma pooled rescues losses required_vs_seven nll".split()
    )
    ci = {}
    for i, k in enumerate(
        ["14m", "31m", "70m", "mean3", "mean2", "self", "to31", "to70"]
    ):
        v = y[:, :, i]
        w.writerow(
            [
                k,
                *v.sum(0),
                v.sum(),
                (v & ~base).sum(),
                (~v & base).sum(),
                (v.ravel() & ~old).sum(),
                a[:, 8 + i].mean(),
            ]
        )
        if i != 7:
            diff = (y[:, :, 7].astype(int) - v).mean(1)
            ci[k] = np.quantile(diff[idx].mean(1), [0.025 / 7, 1 - 0.025 / 7]).tolist()
    out = dict(
        intervals=ci,
        seven_oracle=int(old.sum()),
        eight_oracle=int(full.sum()),
        passed=min(v[0] for v in ci.values()) > 0,
    )
    if "--save" in sys.argv:
        Path("results.csv").write_text(f.getvalue())
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert Path("results.csv").read_text() == f.getvalue()
    assert json.loads(Path("summary.json").read_text()) == out
    print(out)


if __name__ == "__main__":
    main()
