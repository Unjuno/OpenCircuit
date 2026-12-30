import json, sys
from pathlib import Path
import numpy as np


def main():
    cfg = json.loads(Path("config.yaml").read_text())
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../85/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1).reshape(12, 21, 6, 4)
    lp = a[..., :3]
    hit = a[..., 3]
    assert np.isfinite(lp).all() and (lp <= 0).all() and np.isin(hit, [0, 1]).all()
    assert np.array_equal(hit[:, :, ::2], hit[:, :, 1::2])
    idx = np.random.default_rng(cfg["seed"]).integers(12, size=(20000, 12))
    means = lp.reshape(12, 7, 3, 6, 3).mean((1, 4))
    gain = means[:, :, 2] - means[:, :, 0]
    effects = dict(help=gain[:, 0], harm=-gain[:, 1], copy=gain[:, 2])
    assert not (hit[:, 1::3] * hit[:, 2::3]).any()
    ci = {
        k: np.quantile(v[idx].mean(1), [0.025 / 3, 1 - 0.025 / 3]).tolist()
        for k, v in effects.items()
    }
    out = dict(intervals=ci, passed=min(v[0] for v in ci.values()) > 0)
    csv = "condition,method,logp,perplexity,hits,gains,losses\n"
    for i, condition in enumerate(["valid", "misled", "distractor"]):
        for j, k in enumerate(
            ["base", "scale", "self", "scaled_self", "neighbor", "scaled_neighbor"]
        ):
            m = means[:, i, j].mean()
            b = hit[:, i::3, j % 2].astype(bool)
            y = hit[:, i::3, j].astype(bool)
            csv += f"{condition},{k},{m:.9f},{np.exp(-m):.9f},{y.sum()},{(y & ~b).sum()},{(~y & b).sum()}\n"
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
