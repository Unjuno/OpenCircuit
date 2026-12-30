import json, sys, time
from pathlib import Path
import numpy as np


def utility(hit, copy, condition, cost):
    return hit[:, 0].astype(int) + hit[:, condition] - cost * copy[:, condition]


def main():
    start = time.monotonic()
    cfg = json.loads(Path("config.yaml").read_text())
    cut = json.loads(Path("../97/summary.json").read_text())["threshold"]
    a = np.loadtxt("../117/audit.csv", delimiter=",", skiprows=1)
    assert a.shape == (144, 14)
    active = a[:, 13].astype(np.float32) > np.float32(cut)

    def paths(x):
        return (
            np.column_stack([x, np.where(active, x[:, 4], x[:, 1])])
            .reshape(48, 3, 6)
            .astype(bool)
        )

    hit, copy = paths(a[:, :5]), paths(a[:, 5:10])
    assert np.array_equal(hit[:, :, 5].flatten(), a[:, 12])
    assert not (hit[:, 1:] & copy[:, 1:]).any()
    idx = np.random.default_rng(cfg["seed"]).integers(12, size=(cfg["draws"], 12))
    names = ["base", "instruct", "mix", "self", "transfer", "gate"]
    csv = "condition,cost," + ",".join(names) + "\n"
    ci = {}
    for c, label in [(1, "first"), (2, "selected")]:
        for cost in (0, 0.5, 1, 2):
            u = utility(hit, copy, c, cost)
            csv += ",".join(map(str, [label, cost, *u.sum(0)])) + "\n"
            if c == 2 and cost == 1:
                for j in [0, 1, 2, 4]:
                    d = (u[:, 5] - u[:, j]).reshape(12, 4).mean(1)
                    ci[names[j]] = np.quantile(
                        d[idx].mean(1), [0.00625, 0.99375]
                    ).tolist()
    out = dict(intervals=ci, passed=min(v[0] for v in ci.values()) > 0)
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
