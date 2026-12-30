import json, sys, time
from pathlib import Path
import numpy as np


def predict(x, y, test):
    mu = x.mean(0)
    sd = x.std(0)
    sd[sd == 0] = 1
    z = (x - mu) / sd
    coef = np.linalg.solve(z.T @ z + 10 * np.eye(x.shape[1]), z.T @ (y - y.mean()))
    return y.mean() + (test - mu) / sd @ coef


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1)
    assert (
        a.shape == (540, 14)
        and np.isfinite(a).all()
        and np.isin(a[:, 10:], [0, 1]).all()
    )
    assert a[:, 5].min() >= -1e-12 and a[:, 5].max() <= np.log(2) + 1e-12
    dev, t = a[:180], a[180:]
    start = time.monotonic()
    pred = np.column_stack(
        [predict(dev[:, :k], dev[:, 7] - dev[:, 6], t[:, :k]) for k in (3, 6)]
    )
    elapsed = time.monotonic() - start
    choice = (pred > 0).astype(int)

    def select(i):
        return np.column_stack(
            [t[:, i : i + 4], t[np.arange(360)[:, None], i + choice]]
        )

    lp = select(6)
    hits = select(10).reshape(120, 3, 6).all(1)
    names = ["base", "small", "mix", "instruct", "recipient", "extended"]
    errors = (pred - (lp[:, 1] - lp[:, 0])[:, None]) ** 2
    effects = {k: lp[:, 5] - lp[:, j] for j, k in enumerate(names[:5])}
    effects["mse"] = errors[:, 0] - errors[:, 1]
    idx = np.random.default_rng(11101).integers(8, size=(20000, 8))
    ci = {
        k: np.quantile(
            d.reshape(8, 45).mean(1)[idx].mean(1), [0.025 / 6, 1 - 0.025 / 6]
        ).tolist()
        for k, d in effects.items()
    }
    out = dict(
        selected=choice.sum(0).tolist(),
        mse=errors.mean(0).tolist(),
        intervals=ci,
        passed=min(v[0] for v in ci.values()) > 0,
    )
    csv = "method,mean_logp,hits,rescues,losses,novel\n"
    b = hits[:, 0]
    for j, k in enumerate(names):
        y = hits[:, j]
        csv += f"{k},{lp[:, j].mean():.10f},{y.sum()},{(y & ~b).sum()},{(~y & b).sum()},{(y & ~b & ~hits[:, 3]).sum()}\n"
    if "--save" in sys.argv:
        Path("training.json").write_text(
            json.dumps(
                dict(
                    seconds_fit_predict=elapsed,
                    coefficients=11,
                    normalization_statistics=18,
                    gram_rhs_flops=19440,
                )
            )
        )
        Path("results.csv").write_text(csv)
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert (
        json.loads(Path("summary.json").read_text()) == out
        and Path("results.csv").read_text() == csv
    )
    print(out, csv)


if __name__ == "__main__":
    main()
