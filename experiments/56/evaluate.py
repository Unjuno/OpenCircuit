import sys, csv, json, io
from pathlib import Path
import numpy as np
from policy import rules


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../11/environment.json").read_text())[
            "frozen_before_and_after"
        ]
    )
    h = np.loadtxt(
        "audit.csv", delimiter=",", skiprows=1, usecols=range(5), dtype=int
    ).astype(bool)
    q = np.loadtxt("choices.csv", delimiter=",", skiprows=1, dtype=int)
    assert np.array_equal(q[:, 1:], np.tile(rules(h[512:768]), (256, 1)))
    assert np.isin(q, range(5)).all()
    d = {
        k: np.full(2048, i)
        for i, k in enumerate(["14m", "31m", "mean", "self", "transfer"])
    }
    d.update(zip(["gate", "separator", "ending"], q.T))
    y = {k: h[768:][np.arange(2048), a].reshape(256, 4, 2).all(2) for k, a in d.items()}
    draws = np.random.default_rng(5601).integers(256, size=(20000, 256), dtype=np.int16)
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "path colon_comma equals_newline colon_newline equals_comma familiar crossed self_queries transfer_queries".split()
    )
    ci = {}
    for k, b in y.items():
        w.writerow(
            [
                k,
                *b.sum(0),
                b[:, :2].sum(),
                b[:, 2:].sum(),
                (d[k] == 3).sum(),
                (d[k] == 4).sum(),
            ]
        )
        if k != "gate":
            delta = (y["gate"][:, 2:].astype(int) - b[:, 2:]).mean(1)
            ci[k] = np.quantile(
                delta[draws].mean(1), [0.025 / 7, 1 - 0.025 / 7]
            ).tolist()
    out = dict(intervals=ci, passed=min(v[0] for v in ci.values()) > 0)
    if "--save" in sys.argv:
        Path("results.csv").write_text(f.getvalue())
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert Path("results.csv").read_text() == f.getvalue()
    assert json.loads(Path("summary.json").read_text()) == out
    print(out)


if __name__ == "__main__":
    main()
