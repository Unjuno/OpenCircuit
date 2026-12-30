import json, sys
from pathlib import Path
import numpy as np


def main():
    cfg = json.loads(Path("config.yaml").read_text())
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../85/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1).reshape(12, 16, 6, 4)
    lp = a[..., :3]
    hit = a[..., 3]
    assert np.isfinite(lp).all() and (lp <= 0).all() and np.isin(hit, [0, 1]).all()
    assert np.array_equal(hit[:, :, ::2], hit[:, :, 1::2])
    idx = np.random.default_rng(cfg["seed"]).integers(12, size=(20000, 12))
    means = lp.mean((1, 3))
    ci = {}
    for j in (0, 1, 4, 5):
        d = means[:, 2 + j % 2] - means[:, j]
        ci[str(j)] = np.quantile(d[idx].mean(1), [0.00625, 0.99375]).tolist()
    out = dict(intervals=ci, passed=min(x[0] for x in ci.values()) > 0)
    csv = "method,mean_log_probability,perplexity,exact\n"
    for j, k in enumerate(
        ["base", "scale", "self", "scaled_self", "neighbor", "scaled_neighbor"]
    ):
        m = means[:, j].mean()
        csv += f"{k},{m:.9f},{np.exp(-m):.9f},{hit[:, :, j].sum():.0f}\n"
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
