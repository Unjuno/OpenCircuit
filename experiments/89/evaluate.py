from pathlib import Path
import json, sys, runpy
import numpy as np

pairs = runpy.run_path("../86/evaluate.py")["pairs"]


def contrasts(y):
    ranked = y[..., 1, :]
    copied = y[..., 2, :]
    rule = np.stack([ranked[:, 0], copied[:, 1]], 1)
    diff = ranked[..., 3].astype(float) - copied[..., 3]
    effects = {"first_rank": diff[:, 0].mean(1), "last_copy": -diff[:, 1].mean(1)}
    for j, name in enumerate(["14m", "31m", "mean"]):
        effects[name] = rule[..., 3].mean((1, 2)) - rule[..., j].mean((1, 2))
    return effects, rule


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../86/environment.json").read_text())["frozen"]
    )
    y = pairs(np.loadtxt("audit.csv", delimiter=",", skiprows=1, dtype=int))
    effects, rule = contrasts(y)
    idx = np.random.default_rng(8901).integers(128, size=(20000, 128))
    ci = {
        k: np.quantile(d[idx].mean(1), [0.005, 0.995]).tolist()
        for k, d in effects.items()
    }
    out = dict(intervals=ci, passed=min(v[0] for v in ci.values()) > 0)
    csv = (
        "method,rank_first,copy_first,rank_last,copy_last,rule,self_wins,self_losses\n"
    )
    s = rule[..., 3]
    for j, name in enumerate(["14m", "31m", "mean", "self", "transfer", "gate"]):
        b = rule[..., j]
        csv += (
            ",".join(
                map(
                    str,
                    [
                        name,
                        *y[:, :, :, 1:, j].sum((0, 2)).flatten(),
                        b.sum(),
                        (s & ~b).sum(),
                        (~s & b).sum(),
                    ],
                )
            )
            + "\n"
        )
    if "--save" in sys.argv:
        Path("results.csv").write_text(csv)
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert (
        Path("results.csv").read_text() == csv
        and json.loads(Path("summary.json").read_text()) == out
    )
    print(out, csv)


if __name__ == "__main__":
    main()
