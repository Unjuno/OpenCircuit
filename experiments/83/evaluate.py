import json, sys, time
from pathlib import Path
import numpy as np


def decompose(base, alt):
    bits = np.array([1, 2])
    return np.bincount(((~base) @ bits)[alt.all(-1)], minlength=4)[1:].tolist()


def main():
    start = time.monotonic()
    cfg = json.loads(Path("config.yaml").read_text())
    a = np.loadtxt("../77/audit.csv", delimiter=",", skiprows=1, dtype=int)
    assert np.array_equal(a[:, 6], np.tile([0, 2], 512))
    p = np.column_stack([a[:, :5], a[np.arange(1024), a[:, 5]]]).reshape(512, 2, 6)
    hits = p == np.array([0, 2])[None, :, None]
    csv = "method,first_correct,last_correct,same_first,same_middle,same_last\n"
    for j, k in enumerate(["14m", "31m", "mean", "self", "transfer", "gate"]):
        first, last = p[:, :, j].T
        same = np.bincount(first[first == last], minlength=3)
        csv += ",".join(map(str, [k, *hits[:, :, j].sum(0), *same])) + "\n"
    b, y = hits[:, :, 0], hits[:, :, 3]
    d = (y.astype(int) - b).reshape(128, 4, 2).mean(1)
    idx = np.random.default_rng(cfg["seed"]).integers(128, size=(cfg["draws"], 128))
    ci = np.quantile(d[idx].mean(1), [0.0125, 0.9875], axis=0)
    out = dict(
        gains=decompose(b, y),
        losses=decompose(y, b),
        lower=ci[0].tolist(),
        upper=ci[1].tolist(),
        balanced=bool(ci.min() > 0),
    )
    assert sum(out["gains"]) - sum(out["losses"]) == 15
    if "--save" in sys.argv:
        Path("summary.json").write_text(json.dumps(out, indent=2))
        Path("results.csv").write_text(csv)
        Path("environment.json").write_text(
            json.dumps(
                dict(
                    numpy=np.__version__,
                    seconds=time.monotonic() - start,
                    model_calls=0,
                    updated=0,
                ),
                indent=2,
            )
        )
    assert (
        json.loads(Path("summary.json").read_text()) == out
        and Path("results.csv").read_text() == csv
    )
    print(out, csv)


if __name__ == "__main__":
    main()
