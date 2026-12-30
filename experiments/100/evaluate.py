import numpy as np
from pathlib import Path
import json, time, sys


def differences(a, cut):
    b = a[..., 1:4].mean(-1)
    s = a[..., 5:8].mean(-1)
    y = np.where(a[..., 0] > cut, s, b)
    return np.stack([y - b, y - s], -1).mean(1)


def main():
    start = time.monotonic()
    cfg = json.loads(Path("config.yaml").read_text())
    cut = json.loads(Path("../97/summary.json").read_text())["threshold"]
    ix = np.random.default_rng(cfg["seed"]).integers(8, size=(20000, 8))
    csv = "phase,valid_fraction,control,gain,low,high\n"
    flags = []
    for k in (97, 98):
        a = np.loadtxt(f"../{k}/audit.csv", delimiter=",", skiprows=1)
        if k == 97:
            a = a.reshape(12, 8, 2, 9)[4:]
        else:
            a = a.reshape(8, 7, 5, 9)
            best = 1 + a[:, :, 1:, 0].argmax(-1)
            a = np.stack([a[:, :, 0], a[np.arange(8)[:, None], np.arange(7), best]], 2)
        d = differences(a, cut)
        for p in cfg["prevalence"]:
            v = p * d[:, 0] + (1 - p) * d[:, 1]
            ci = np.quantile(v[ix].mean(1), [0.025 / 20, 1 - 0.025 / 20], axis=0)
            flags.append(bool(ci[0].min() > 0))
            for j, name in enumerate(["base", "self"]):
                csv += f"{k},{p},{name},{v[:, j].mean():.8f},{ci[0, j]:.8f},{ci[1, j]:.8f}\n"
    out = dict(passed=all(flags), both_positive=flags)
    if "--save" in sys.argv:
        Path("results.csv").write_text(csv)
        Path("summary.json").write_text(json.dumps(out, indent=2))
        Path("environment.json").write_text(
            json.dumps(
                dict(
                    numpy=np.__version__,
                    seconds=time.monotonic() - start,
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
