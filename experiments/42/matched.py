import json, runpy, time
import numpy as np
from pathlib import Path


def main():
    start = time.monotonic()
    prior = runpy.run_path("../38/evaluate.py")
    features = np.load("features.npz")["x"]
    development = np.loadtxt(
        "../37/audit.csv", skiprows=1, max_rows=640, delimiter=",", dtype=int
    )
    runs, it = prior["train"](features, development, 10)
    p = runs.mean(0)[128:]
    choose = prior["gate"].choose
    base = choose(p, 3, 0.10)
    full = choose(p, 4, 0.10)
    assert np.array_equal(
        full, np.genfromtxt("choices.csv", names=True, delimiter=",", dtype=int)["full"]
    )
    np.savetxt("matched.csv", base, fmt="%d", header="weighted_menu", comments="")
    y = np.loadtxt("audit.csv", skiprows=641, delimiter=",", dtype=int).astype(bool)
    a, b = [prior["gate"].paired(y, d) for d in (base, full)]
    diff = b.astype(int) - a
    draws = np.random.default_rng(4203).integers(
        1024, size=(20000, 1024), dtype=np.int16
    )
    ci = np.quantile(diff[draws].mean(1), [0.025, 0.975]).tolist()
    Path("matched.json").write_text(
        json.dumps(
            dict(
                weighted_menu=int(a.sum()),
                transfer_menu=int(b.sum()),
                gains=int((b & ~a).sum()),
                losses=int((a & ~b).sum()),
                interval=ci,
                positive=ci[0] > 0,
                iterations=it,
                seconds=time.monotonic() - start,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
