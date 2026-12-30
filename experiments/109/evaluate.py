from pathlib import Path
import numpy as np
import json, sys


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1).reshape(8, 15, 34)
    x = a[:, :, :28].reshape(8, 15, 7, 4)
    lp = x[..., :3]
    hit = x[..., 3].astype(bool)
    assert np.isfinite(a).all() and np.isin(x[..., 3], [0, 1]).all()
    slope = a[:, :, 28:31]
    kl = a[:, :, 31:]
    assert kl.min() >= -1e-10
    np.testing.assert_allclose(slope - kl, lp[:, :, 4] - lp[:, :, 0], atol=1e-10)
    np.testing.assert_allclose(
        lp[:, :, 2], np.logaddexp(lp[:, :, 0], lp[:, :, 1]) - np.log(2), atol=1e-10
    )
    names = ["base", "instruct", "mix", "self", "forward", "reverse", "small"]
    effects = {"slope": slope.mean((1, 2))}
    csv = "method,mean_logp,perplexity,hits,rescues,losses,novel\n"
    b = hit[..., 0]
    for j, k in enumerate(names):
        if j < 4:
            effects[k] = (lp[:, :, 6] - lp[:, :, j]).mean((1, 2))
        y = hit[..., j]
        m = lp[:, :, j].mean()
        csv += (
            ",".join(
                map(
                    str,
                    [
                        k,
                        m,
                        np.exp(-m),
                        y.sum(),
                        (y & ~b).sum(),
                        (~y & b).sum(),
                        (y & ~hit[..., :2].any(2)).sum(),
                    ],
                )
            )
            + "\n"
        )
    idx = np.random.default_rng(10901).integers(8, size=(20000, 8))
    ci = {
        k: np.quantile(v[idx].mean(1), [0.005, 0.995]).tolist()
        for k, v in effects.items()
    }
    out = dict(
        slope=float(slope.mean()),
        kl=float(kl.mean()),
        intervals=ci,
        favorable=ci["slope"][0] > 0,
        superior=all(ci[k][0] > 0 for k in names[:4]),
    )
    if "--save" in sys.argv:
        Path("summary.json").write_text(json.dumps(out, indent=2))
        Path("results.csv").write_text(csv)
    assert (
        json.loads(Path("summary.json").read_text()) == out
        and Path("results.csv").read_text() == csv
    )
    print(out, csv)


if __name__ == "__main__":
    main()
