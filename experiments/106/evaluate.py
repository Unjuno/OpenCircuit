from pathlib import Path
from itertools import product
import numpy as np
import json, sys, time


def diagnostic(g):
    draws = np.array(list(product(range(4), repeat=4)))
    winners = g[draws].mean(1).argmax(1)
    loo = np.array([np.delete(g, i, axis=0).mean(0).argmax() for i in range(4)])
    return winners, loo, g[np.arange(4), loo]


def main():
    start = time.monotonic()
    p = Path("../105")
    names = [None] + json.loads((p / "config.yaml").read_text())["bank"]
    scores = np.loadtxt(p / "screen.csv", delimiter=",").reshape(4, 8, 9)
    g = (scores - scores[:, :, :1]).mean(1)
    k = g.mean(0).argmax()
    assert names[k] == json.loads((p / "selection.json").read_text())["head"]
    winners, loo, held = diagnostic(g)
    count = np.bincount(winners, minlength=len(names))
    csv = "choice,mean_gain,bootstrap_count,leave_one_count\n"
    for j, h in enumerate(names):
        csv += f"{h},{g[:, j].mean():.10f},{count[j]},{(loo == j).sum()}\n"
    threshold = json.loads(Path("config.yaml").read_text())["minimum"]
    out = dict(
        frequency=float(count[k] / 256),
        held=held.tolist(),
        mean=float(held.mean()),
        passed=bool(
            count[k] / 256 >= threshold and (loo == k).all() and held.mean() > 0
        ),
    )
    if "--save" in sys.argv:
        Path("results.csv").write_text(csv)
        Path("summary.json").write_text(json.dumps(out, indent=2))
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
        Path("results.csv").read_text() == csv
        and json.loads(Path("summary.json").read_text()) == out
    )
    print(out, csv)


if __name__ == "__main__":
    main()
