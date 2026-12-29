import io, sys, json, csv
from pathlib import Path
import numpy as np


def switch(old, agree, advantage):
    return np.where(agree & (advantage > 0), 7, old)


def main():
    expected = json.loads(Path("../11/environment.json").read_text())[
        "frozen_before_and_after"
    ]
    expected.append(json.loads(Path("../14/environment.json").read_text())["frozen"][0])
    assert json.loads(Path("environment.json").read_text())["frozen"] == expected
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1)
    assert a.shape == (1024, 12) and np.isfinite(a).all()
    h = a[:, :8].astype(bool)
    old = a[:, 8].astype(int)
    agree = a[:, 9].astype(bool)
    d = {
        k: np.full(1024, i)
        for k, i in zip(["14m", "31m", "70m", "mean3", "to70"], [0, 1, 2, 3, 7])
    }
    d.update(
        old=old,
        shared=switch(old, agree, a[:, 10]),
        margin=switch(old, agree, a[:, 11]),
    )
    r = np.arange(1024)
    y = {k: h[r, ids].reshape(128, 4, 2).all(2) for k, ids in d.items()}
    base = y["old"]
    oracle = (h[r, old] | (agree & h[:, 7])).reshape(-1, 2).all(1)
    idx = np.random.default_rng(7401).integers(128, size=(20000, 128), dtype=np.int16)
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow("method paired rescues harms to70_queries required".split())
    native = h[:, :7].any(1).reshape(128, 4, 2).all(2)
    ci = {}
    for k, b in y.items():
        w.writerow(
            [
                k,
                b.sum(),
                (b & ~base).sum(),
                (~b & base).sum(),
                (d[k] == 7).sum(),
                (b & ~native).sum(),
            ]
        )
        if k not in ("shared", "margin"):
            delta = (y["shared"].astype(int) - b).mean(1)
            ci[k] = np.quantile(delta[idx].mean(1), [0.025 / 6, 1 - 0.025 / 6]).tolist()
    out = dict(
        agreements=int(agree.sum()),
        oracle=int(oracle.sum()),
        intervals=ci,
        passed=bool(
            y["shared"].sum() > base.sum() and min(v[0] for v in ci.values()) > 0
        ),
    )
    if "--save" in sys.argv:
        Path("results.csv").write_text(f.getvalue())
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert Path("results.csv").read_text() == f.getvalue()
    assert json.loads(Path("summary.json").read_text()) == out
    print(out)


if __name__ == "__main__":
    main()
