import json, time, runpy
from pathlib import Path
import numpy as np


def main():
    start = time.monotonic()
    cross = runpy.run_path("../50/run.py")
    rows = cross["queries"](next(cross["folds"](50))[1])
    prev = runpy.run_path("../38/evaluate.py")
    h = np.loadtxt("../48/audit.csv", delimiter=",", skiprows=641, dtype=int)[
        rows, :5
    ].astype(bool)
    x = np.load("../48/features.npz")["x"][640:][rows]
    test = np.load("../51/features.npz")["x"][640:]
    qs = []
    steps = {}
    for d in (2, 8, 10):
        z = np.vstack([x[:, :d], test[:, :d]])
        pred, it = prev["train"](z, h, d)
        steps[d] = it
        qs.append(prev["gate"].choose(pred.mean(0), 4, 0))
    assert np.array_equal(
        qs[-1],
        np.genfromtxt("../51/choices.csv", delimiter=",", names=True, dtype=int)[
            "mixed"
        ],
    )
    np.savetxt(
        "choices.csv",
        np.column_stack(qs),
        fmt="%d",
        delimiter=",",
        header="source,native_scores,full",
        comments="",
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(steps=steps, seconds=time.monotonic() - start, numpy=np.__version__),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
