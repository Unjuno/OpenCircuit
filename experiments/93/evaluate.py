import sys, json
from pathlib import Path
import numpy as np


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../85/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1).reshape(512, 4, 4)
    lp = a[:, :, :3]
    hit = a[:, :, 3]
    assert np.isfinite(lp).all() and (lp <= 0).all() and np.isin(hit, [0, 1]).all()
    assert np.array_equal(hit[:, 0], hit[:, 1])
    assert np.array_equal(hit[:, 2], hit[:, 3])
    idx = np.random.default_rng(9301).integers(64, size=(20000, 64))
    ci = {}
    csv = "method,logp1,logp2,logp3,average,perplexity,pairs\n"
    for j, k in enumerate(["base", "scale", "self", "scaled_self"]):
        v = lp[:, j]
        csv += (
            ",".join(
                map(
                    str,
                    [
                        k,
                        *v.mean(0),
                        v.mean(),
                        np.exp(-v.mean()),
                        hit[:, j].reshape(-1, 2).all(1).sum(),
                    ],
                )
            )
            + "\n"
        )
        if j < 2:
            d = (lp[:, 2 + j] - v).reshape(64, -1).mean(1)
            ci[k] = np.quantile(d[idx].mean(1), [0.0125, 0.9875]).tolist()
    out = dict(intervals=ci, passed=min(x[0] for x in ci.values()) > 0)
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
