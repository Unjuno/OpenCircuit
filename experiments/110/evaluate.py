import json, sys, time
from pathlib import Path
import numpy as np


def predict(dev, features):
    x = dev[:, :3]
    y = dev[:, 4] - dev[:, 3]
    mean = x.mean(0)
    sd = x.std(0)
    sd[sd == 0] = 1
    z = (x - mean) / sd
    coef = np.linalg.solve(z.T @ z + 10 * np.eye(3), z.T @ (y - y.mean()))
    return y.mean() + (features - mean) / sd @ coef, y.mean(), coef


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1)
    assert (
        a.shape == (540, 9) and np.isfinite(a).all() and np.isin(a[:, 6:], [0, 1]).all()
    )
    test = a[180:]
    start = time.monotonic()
    pred, constant, coef = predict(a[:180], test[:, :3])
    elapsed = time.monotonic() - start
    choice = (pred > 0).astype(int)
    delta = test[:, 4] - test[:, 3]
    methods = ["base", "small", "mix", "gate"]
    lp = np.column_stack([test[:, 3:6], test[np.arange(360), 3 + choice]])
    hit = (
        np.column_stack([test[:, 6:], test[np.arange(360), 6 + choice]])
        .reshape(120, 3, 4)
        .all(1)
    )
    effects = {k: lp[:, 3] - lp[:, j] for j, k in enumerate(methods[:3])}
    effects["mse"] = (delta - constant) ** 2 - (delta - pred) ** 2
    idx = np.random.default_rng(11001).integers(8, size=(20000, 8))
    ci = {
        k: np.quantile(
            v.reshape(8, 45).mean(1)[idx].mean(1), [0.00625, 0.99375]
        ).tolist()
        for k, v in effects.items()
    }
    out = dict(
        intervals=ci,
        passed=min(v[0] for v in ci.values()) > 0,
        selected=int(choice.sum()),
        coef=coef.tolist(),
        constant=float(constant),
    )
    csv = "method,mean_logp,hits,gains_vs_base,losses_vs_base\n"
    b = hit[:, 0]
    for j, k in enumerate(methods):
        y = hit[:, j]
        csv += (
            f"{k},{lp[:, j].mean():.10f},{y.sum()},{(y & ~b).sum()},{(~y & b).sum()}\n"
        )
    if "--save" in sys.argv:
        Path("training.json").write_text(
            json.dumps(
                dict(
                    seconds_fit_predict=elapsed,
                    coefficients=4,
                    normalization_statistics=6,
                    gram_and_rhs_flops=4320,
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
