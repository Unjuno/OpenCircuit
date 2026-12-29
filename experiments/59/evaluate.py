import sys, csv, json, io
from pathlib import Path
import numpy as np


def draws(seed):
    x = np.random.default_rng(seed).integers(32, size=(20000, 4, 32), dtype=np.int16)
    return (x + np.arange(4, dtype=np.int16)[:, None] * 32).reshape(-1, 128)


def interval(delta, idx):
    blocks = delta.reshape(128, 32).mean(1)
    return np.quantile(blocks[idx].mean(1), [0.005, 0.995]).tolist()


def main():
    c = json.loads(Path("config.yaml").read_text())
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../11/environment.json").read_text())[
            "frozen_before_and_after"
        ]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1)
    assert a.shape == (4096, 11) and np.isfinite(a).all()
    assert np.isin(a[:, [0, 1, 2, 3, 4, 10]], [0, 1]).all()
    h = a[:, :5].astype(bool)
    loss = a[:, 5:10]
    idx = draws(c["seed"])
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow("book method hits nll ppl self_rescues self_harms".split())
    y = h[:, 3]
    ci = {}
    for j, k in enumerate(["14m", "31m", "mean", "self", "control"]):
        if j != 3:
            ci[k] = interval(y.astype(int) - h[:, j], idx)
        for i, name in enumerate(c["books"] + ["all"]):
            sl = slice(1024 * i, 1024 * (i + 1)) if i < 4 else slice(None)
            base = h[sl, j]
            n = loss[sl, j].mean()
            w.writerow(
                [
                    name,
                    k,
                    base.sum(),
                    n,
                    np.exp(n),
                    (y[sl] & ~base).sum(),
                    (~y[sl] & base).sum(),
                ]
            )
    nll = interval(loss[:, 0] - loss[:, 3], idx)
    strata = {}
    for i in [0, 1]:
        mask = a[:, 10] == i
        strata[str(i)] = dict(
            count=int(mask.sum()),
            gained=int((mask & y & ~h[:, 0]).sum()),
            lost=int((mask & ~y & h[:, 0]).sum()),
        )
    out = dict(
        intervals=ci,
        nll=nll,
        strata=strata,
        passed=min(x[0] for x in ci.values()) > 0 and nll[0] > -0.01,
    )
    if "--save" in sys.argv:
        Path("results.csv").write_text(f.getvalue())
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert Path("results.csv").read_text() == f.getvalue()
    assert json.loads(Path("summary.json").read_text()) == out
    print(out)


if __name__ == "__main__":
    main()
