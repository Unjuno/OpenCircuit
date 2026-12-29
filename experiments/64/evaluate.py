import json, csv, io, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr


def forecast(x, model):
    b, w = model["coefficients"]
    return np.maximum(0, b + w * np.abs(x))


def main():
    cfg = json.loads(Path("config.yaml").read_text())
    model = json.loads(Path("../63/environment.json").read_text())
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../11/environment.json").read_text())[
            "frozen_before_and_after"
        ]
    )
    x = np.loadtxt("audit.csv", delimiter=",", skiprows=1, usecols=24).reshape(2, 512)
    pred = forecast(x, model)
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1, usecols=range(24)).reshape(
        2, 512, 8, 3
    )
    assert np.isfinite(a).all() and np.isfinite(pred).all()
    vals = a[:, :, :, 2]
    signed = vals[:, :, 7] - vals[:, :, 4] - vals[:, :, 5] + vals[:, :, 3]
    rng = np.random.default_rng(cfg["seed"])
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow("book path hits mean_nll".split())
    stats = {}
    for i, book in enumerate(cfg["books"]):
        target = np.abs(signed[i])
        d = (target - model["baseline"]) ** 2 - (target - pred[i]) ** 2
        idx = rng.integers(16, size=(20000, 16))
        ci = np.quantile(
            d.reshape(16, 32).mean(1)[idx].mean(1), [0.0125, 0.9875]
        ).tolist()
        stats[str(book)] = dict(
            baseline=float(np.mean((target - model["baseline"]) ** 2)),
            predicted=float(np.mean((target - pred[i]) ** 2)),
            oracle_constant=float(target.var()),
            ci=ci,
            rho=float(spearmanr(pred[i], target).statistic),
            signed_zero=float(np.mean(signed[i] ** 2)),
            signed_forecast=float(np.mean((x[i] - signed[i]) ** 2)),
        )
        for j, k in enumerate(
            ["14m", "31m", "mean", "anchor", "first", "second", "additive", "joint"]
        ):
            w.writerow([book, k, int(a[i, :, j, 0].sum()), a[i, :, j, 1].mean()])
    out = dict(
        books=stats, passed=all(v["ci"][0] > 0 and v["rho"] > 0 for v in stats.values())
    )
    if "--save" in sys.argv:
        Path("summary.json").write_text(json.dumps(out, indent=2))
        Path("results.csv").write_text(f.getvalue())
    assert Path("results.csv").read_text() == f.getvalue()
    assert json.loads(Path("summary.json").read_text()) == out
    print(out)


if __name__ == "__main__":
    main()
