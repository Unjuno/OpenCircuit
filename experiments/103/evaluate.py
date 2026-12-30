import json, sys, time
from pathlib import Path
import numpy as np


def extremes(a):
    s = a[..., 0]
    idx = np.stack([s.argmin(2), s.argmax(2)], 2)
    return np.take_along_axis(a, idx[..., None], axis=2)


def main():
    start = time.monotonic()
    cfg = json.loads(Path("config.yaml").read_text())
    cut = json.loads(Path("../97/summary.json").read_text())["threshold"]
    a = np.loadtxt("../102/audit.csv", delimiter=",", skiprows=1).reshape(8, 8, 5, 21)
    t = extremes(a[:, :, 1:])
    assert np.isfinite(t).all()
    harm = (t[..., 1:4] - t[..., 13:16]).mean(-1)
    adj = (t[..., 1:4] - t[..., 17:20]).mean(-1)
    d = (harm[:, :, 1] - harm[:, :, 0]).mean(1)
    ix = np.random.default_rng(cfg["seed"]).integers(8, size=(cfg["draws"], 8))
    ci = np.quantile(d[ix].mean(1), [0.025, 0.975]).tolist()
    out = dict(estimate=float(d.mean()), interval=ci, passed=ci[0] > 0)
    csv = "condition,shown_logp,above_cutoff,harm,neighbor_harm\n"
    for j, k in enumerate(["low", "high"]):
        z = t[:, :, j, 0]
        csv += f"{k},{z.mean():.9f},{(z > cut).sum()},{harm[:, :, j].mean():.9f},{adj[:, :, j].mean():.9f}\n"
    if "--save" in sys.argv:
        Path("summary.json").write_text(json.dumps(out, indent=2))
        Path("results.csv").write_text(csv)
        Path("environment.json").write_text(
            json.dumps(
                dict(
                    seconds=time.monotonic() - start,
                    numpy=np.__version__,
                    model_calls=0,
                    updates=0,
                )
            )
        )
    assert (
        json.loads(Path("summary.json").read_text()) == out
        and Path("results.csv").read_text() == csv
    )
    print(out, csv)


if __name__ == "__main__":
    main()
