import json, sys
from pathlib import Path
import numpy as np


def main():
    from selection import select

    selected = json.loads(Path("selection.json").read_text())
    scores = np.loadtxt("screen.csv", delimiter=",")
    assert scores.shape == (32, 9) and np.isfinite(scores).all()
    assert selected["head"] == select(
        scores, json.loads(Path("config.yaml").read_text())["bank"]
    )
    assert (
        selected["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1).reshape(8, 16, 7, 4)
    lp = a[..., :3]
    hit = a[..., 3].astype(bool)
    assert np.isfinite(a).all() and np.isin(a[..., 3], [0, 1]).all()
    np.testing.assert_allclose(
        lp[..., 3, :],
        np.logaddexp(lp[..., 0, :], lp[..., 1, :]) - np.log(2),
        atol=1e-12,
    )
    idx = np.random.default_rng(10501).integers(8, size=(20000, 8))
    ci = {}
    csv = "method,logp,perplexity,hits,transfer_wins,transfer_losses\n"
    y = hit[..., 6]
    for j, k in enumerate(
        ["base", "instruct", "mean", "mix", "self", "fixed", "transfer"]
    ):
        b = hit[..., j]
        m = lp[:, :, j].mean()
        csv += f"{k},{m:.9f},{np.exp(-m):.9f},{b.sum()},{(y & ~b).sum()},{(~y & b).sum()}\n"
        if j < 6:
            d = (lp[:, :, 6] - lp[:, :, j]).mean((1, 2))
            ci[k] = np.quantile(d[idx].mean(1), [0.025 / 6, 1 - 0.025 / 6]).tolist()
    out = dict(
        intervals=ci,
        passed=min(v[0] for v in ci.values()) > 0,
        novel=int((y & ~hit[..., :2].any(2)).sum()),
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
