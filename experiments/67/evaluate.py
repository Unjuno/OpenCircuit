import csv, io, sys, json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata


def correlations(a):
    r = rankdata(a, axis=-1)
    r -= r.mean(-1, keepdims=True)
    r /= np.linalg.norm(r, axis=-1, keepdims=True)
    return (r[..., 1:, :] * r[..., :1, :]).sum(-1)


def main():
    cfg = json.loads(Path("config.yaml").read_text())
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../11/environment.json").read_text())[
            "frozen_before_and_after"
        ]
    )
    data = np.loadtxt("audit.csv", skiprows=1, delimiter=",").reshape(3, 2, 256, 10)
    assert np.isfinite(data).all() and (data[0:1, :, :, :2] == data[:, :, :, :2]).all()
    a = data.transpose(0, 1, 3, 2)
    y = abs(a[:, :, 5] - a[:, :, 2] - a[:, :, 3] + a[:, :, 1])
    values = np.concatenate([y[:, :, None, :], abs(a[:, :, 6:])], axis=2)
    rho = correlations(values)
    rng = np.random.default_rng(cfg["seed"])
    samples = np.zeros((5000, 4))
    for j in range(2):
        idx = (rng.integers(16, size=(5000, 16, 1)) * 16 + np.arange(16)).reshape(
            5000, 256
        )
        for k in range(0, 5000, 100):
            draw = np.take(values[:, j], idx[k : k + 100], axis=-1).transpose(
                2, 0, 1, 3
            )
            samples[k : k + 100] += correlations(draw).mean(1) / 2
    diff = samples[:, :1] - samples[:, 1:3]
    lo, hi = np.quantile(diff, [0.0125, 0.9875], axis=0)
    out = dict(
        mean=rho.mean((0, 1)).tolist(),
        lower=lo.tolist(),
        upper=hi.tolist(),
        passed=bool((lo > 0).all()),
    )
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "later earlier book partition rms weighted covariance anchor_hits joint_hits".split()
    )
    for i, pair in enumerate(cfg["pairs"]):
        for j, book in enumerate(cfg["books"]):
            w.writerow(
                [*pair, book, *rho[i, j], int(a[i, j, 0].sum()), int(a[i, j, 4].sum())]
            )
    if "--save" in sys.argv:
        Path("results.csv").write_text(f.getvalue())
        Path("summary.json").write_text(json.dumps(out, indent=2))
    prior = json.loads(Path("summary.json").read_text())
    assert prior["passed"] == out["passed"]
    for k in ["mean", "lower", "upper"]:
        np.testing.assert_allclose(prior[k], out[k], atol=1e-12)
    np.testing.assert_allclose(
        np.loadtxt("results.csv", delimiter=",", skiprows=1),
        np.loadtxt(io.StringIO(f.getvalue()), delimiter=",", skiprows=1),
        atol=1e-12,
    )
    print(out)


if __name__ == "__main__":
    main()
