import json, csv, io, sys, time
from pathlib import Path
import numpy as np


def excess(g, s):
    return (g * s).sum(-2) - g.sum(-2) * s.mean(-2)


def main():
    start = time.monotonic()
    cfg = json.loads(Path("config.yaml").read_text())
    rng = np.random.default_rng(cfg["seed"])
    passed = True
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "book first_selected last_selected first_excess last_excess lower_total upper_total".split()
    )
    for k in cfg["books"]:
        a = np.loadtxt(f"../{k}/audit.csv", delimiter=",", skiprows=641, dtype=np.int8)
        g = (a[:, 4] - a[:, 0]).reshape(1024, 2)
        s = (
            np.genfromtxt(f"../{k}/choices.csv", names=True, delimiter=",", dtype=int)[
                "full"
            ]
            == 4
        ).reshape(1024, 2)
        samples = []
        for i in range(0, cfg["resamples"], 500):
            idx = rng.integers(1024, size=(500, 1024), dtype=np.int16)
            samples.extend(excess(g[idx], s[idx]).sum(1))
        lo, hi = np.quantile(samples, [0.025 / 3, 1 - 0.025 / 3])
        if lo <= 0:
            passed = False
        w.writerow([k, *s.sum(0), *excess(g, s), lo, hi])
    if "--save" in sys.argv:
        Path("environment.json").write_text(
            json.dumps(dict(seconds=time.monotonic() - start, numpy=np.__version__))
        )
        Path("results.csv").write_text(f.getvalue())
        Path("summary.json").write_text(json.dumps(dict(passed=passed)))
    assert Path("results.csv").read_text() == f.getvalue()
    assert json.loads(Path("summary.json").read_text()) == dict(passed=passed)
    print(f.getvalue())


if __name__ == "__main__":
    main()
