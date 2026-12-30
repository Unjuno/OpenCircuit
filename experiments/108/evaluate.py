import json, sys
from pathlib import Path
import numpy as np


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1).reshape(8, 7, 9, 4)
    lp = a[..., :3]
    hit = a[..., 3].astype(bool)
    assert np.isfinite(a).all() and np.isin(a[..., 3], [0, 1]).all()
    np.testing.assert_allclose(
        lp[..., 3, :],
        np.logaddexp(lp[..., 0, :], lp[..., 1, :]) - np.log(2),
        atol=1e-12,
    )
    idx = np.random.default_rng(10801).integers(8, size=(20000, 8))
    names = [
        "base",
        "instruct",
        "mean",
        "mix",
        "head",
        "attention",
        "mlp",
        "matched_attention",
        "matched_mlp",
    ]
    ci = {}
    for i in [7, 8]:
        ci[names[i]] = {}
        for j in [0, 4, 3, i - 2]:
            d = (lp[:, :, i] - lp[:, :, j]).mean((1, 2))
            ci[names[i]][names[j]] = np.quantile(
                d[idx].mean(1), [0.025 / 8, 1 - 0.025 / 8]
            ).tolist()
    csv = "method,logp,perplexity,absolute_change,hits,rescues,losses,novel\n"
    b = hit[..., 0]
    for j, k in enumerate(names):
        y = hit[..., j]
        m = lp[:, :, j].mean()
        absolute = np.abs(lp[:, :, j] - lp[:, :, 0]).mean()
        csv += (
            ",".join(
                map(
                    str,
                    [
                        k,
                        m,
                        np.exp(-m),
                        absolute,
                        y.sum(),
                        (y & ~b).sum(),
                        (~y & b).sum(),
                        (y & ~hit[..., :2].any(2)).sum(),
                    ],
                )
            )
            + "\n"
        )
    out = dict(
        intervals=ci,
        mitigation={names[i]: ci[names[i]][names[i - 2]][0] > 0 for i in (7, 8)},
        superiority={
            k: min(v[names[j]][0] for j in (0, 4, 3)) > 0 for k, v in ci.items()
        },
    )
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
