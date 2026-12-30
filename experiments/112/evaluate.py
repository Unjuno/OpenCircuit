import json, sys, time
from pathlib import Path
import numpy as np


def ceiling(h):
    return h.any(1).reshape(-1, 3).all(1)


def main():
    start = time.monotonic()
    cfg = json.loads(Path("config.yaml").read_text())
    a = np.loadtxt("../111/audit.csv", delimiter=",", skiprows=1)[180:]
    assert a.shape == (360, 14)
    h = a[:, 10:12].astype(bool)
    b, s = h.T
    y = ceiling(h)
    g = np.maximum(a[:, 7] - a[:, 6], 0).reshape(8, 45).mean(1)
    idx = np.random.default_rng(cfg["seed"]).integers(8, size=(cfg["draws"], 8))
    ci = np.quantile(g[idx].mean(1), [0.025, 0.975]).tolist()
    base = b.reshape(-1, 3).all(1)
    gate = int(
        np.loadtxt("../111/results.csv", delimiter=",", skiprows=1, usecols=2)[-1]
    )
    out = dict(
        ceiling=int(y.sum()),
        above_gate=int(y.sum() - gate),
        gain=float(g.mean()),
        interval=ci,
        available=bool((y & ~base).any()),
    )
    csv = (
        "both_correct,base_only,transfer_only,both_wrong\n"
        + ",".join(
            map(str, [(b & s).sum(), (b & ~s).sum(), (~b & s).sum(), (~b & ~s).sum()])
        )
        + "\n"
    )
    if "--save" in sys.argv:
        Path("results.csv").write_text(csv)
        Path("summary.json").write_text(json.dumps(out, indent=2))
        Path("environment.json").write_text(
            json.dumps(
                dict(
                    seconds=time.monotonic() - start,
                    numpy=np.__version__,
                    updates=0,
                    model_calls=0,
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
