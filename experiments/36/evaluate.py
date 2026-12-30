import csv, json
from pathlib import Path
import numpy as np


def main():
    names = Path("audit.csv").read_text().splitlines()[0].split(",")
    a = np.loadtxt("audit.csv", skiprows=1, dtype=int, delimiter=",")
    assert a.shape == (512, 7) and np.isin(a, [0, 1]).all()
    h = a.reshape(128, 2, 2, 7).all(2)
    idx = np.random.default_rng(36).integers(128, size=(20000, 128))
    ci = {}
    with open("results.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            ["kind", "path", "hits", "rescue_vs_mean", "harm_vs_mean", "exclusive"]
        )
        for j, k in enumerate(["number", "noun"]):
            base = h[:, j, 2]
            novel = ~h[:, j, :3].any(1)
            for i, y in enumerate(h[:, j].T):
                w.writerow(
                    [
                        k,
                        names[i],
                        y.sum(),
                        (y & ~base).sum(),
                        (base & ~y).sum(),
                        (y & novel).sum(),
                    ]
                )
                if j == 1 and i < 6:
                    d = h[:, j, 6].astype(int) - y
                    ci[names[i]] = np.quantile(
                        d[idx].mean(1), [0.025 / 6, 1 - 0.025 / 6]
                    ).tolist()
    Path("summary.json").write_text(
        json.dumps(
            dict(
                intervals=ci,
                passed=bool(
                    min(v[0] for v in ci.values()) > 0 and (h[:, 1, 6] & novel).any()
                ),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
