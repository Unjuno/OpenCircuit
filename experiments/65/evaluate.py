from pathlib import Path
import json, sys, io, csv
import numpy as np
from scipy.stats import rankdata


def unit(x):
    r = rankdata(x)
    r -= r.mean()
    return r / np.linalg.norm(r)


def test_rank(pred, target, rng):
    a = unit(pred).reshape(16, 16)
    b = unit(target).reshape(16, 16)
    products = a @ b.T
    observed = products.trace()
    orders = rng.random((10000, 16)).argsort(1)
    null = products[orders, np.arange(16)].sum(1)
    return observed, (1 + int((null >= observed - 1e-14).sum())) / 10001


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../11/environment.json").read_text())[
            "frozen_before_and_after"
        ]
    )
    c = json.loads(Path("config.yaml").read_text())
    rng = np.random.default_rng(c["seed"])
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1).reshape(3, 2, 256, 7)
    assert np.isfinite(a).all() and (a[:, :, :, :2] == a[:1, :, :, :2]).all()
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "later earlier book rho p signed_correlation zero_mse forecast_mse anchor_hits joint_hits".split()
    )
    count = 0
    for i, (later, earlier) in enumerate(c["pairs"]):
        for j, book in enumerate(c["books"]):
            u, z, b, d, h, y, pred = a[i, j].T
            target = y - b - d + z
            rho, p = test_rank(abs(pred), abs(target), rng)
            if rho > 0 and p < 0.05 / 6:
                count += 1
            w.writerow(
                [
                    later,
                    earlier,
                    book,
                    rho,
                    p,
                    np.corrcoef(pred, target)[0, 1],
                    np.mean(target**2),
                    np.mean((pred - target) ** 2),
                    int(u.sum()),
                    int(h.sum()),
                ]
            )
    out = dict(positive_adjusted=count, passed=count == 6)
    if "--save" in sys.argv:
        Path("summary.json").write_text(json.dumps(out, indent=2))
        Path("results.csv").write_text(f.getvalue())
    assert json.loads(Path("summary.json").read_text()) == out
    tab = np.genfromtxt("results.csv", delimiter=",", skip_header=1)
    assert np.allclose(
        tab,
        np.loadtxt(io.StringIO(f.getvalue()), delimiter=",", skiprows=1),
        rtol=1e-10,
        atol=1e-14,
    )
    print(out)


if __name__ == "__main__":
    main()
