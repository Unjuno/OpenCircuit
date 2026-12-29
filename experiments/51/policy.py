import json, runpy, time
from pathlib import Path
import numpy as np


def main():
    start = time.monotonic()
    cross = runpy.run_path("../50/run.py")
    prior = runpy.run_path("../38/evaluate.py")
    colon, mixed, val, _ = next(cross["folds"](50))
    a, b, v = map(cross["queries"], (colon, mixed, val))
    h = np.loadtxt("../48/audit.csv", delimiter=",", skiprows=641, dtype=int)[
        :, :5
    ].astype(bool)
    x = np.load("../48/features.npz")["x"][640:, :10]
    test = np.load("features.npz")["x"][640:, :10]
    assert test.shape == (2048, 10)
    best = h[v].reshape(2, 128, 2, 5).all(2).sum(1).argmax(1)
    d = {"format": np.repeat(best, 1024)}
    steps = 0
    for name, rows in [("colon", a), ("mixed", b)]:
        fits, it = prior["train"](np.vstack([x[rows], test]), h[rows], 10)
        p = fits.mean(0)
        steps += it
        d[name] = prior["gate"].choose(p, 4, 0)
        if name == "mixed":
            d["native"] = prior["gate"].choose(p, 3, 0)
    np.savetxt(
        "choices.csv",
        np.column_stack(list(d.values())),
        header=",".join(d),
        comments="",
        fmt="%d",
        delimiter=",",
    )
    Path("fit.json").write_text(
        json.dumps(
            dict(best=best.tolist(), steps=steps, seconds=time.monotonic() - start),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
