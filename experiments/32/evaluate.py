import numpy as np
from pathlib import Path
import csv, json


def main():
    names = Path("audit.csv").read_text().splitlines()[0].split(",")
    a = np.loadtxt("audit.csv", skiprows=1, dtype=int, delimiter=",")
    assert a.shape == (1024, 7) and np.isin(a, [0, 1]).all()
    a = a.reshape(128, 4, 2, 7)
    h = a.all(2)
    groups = ["lower", "upper", "number", "noun"]
    with open("results.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["path", "keys", "first", "last", "both", "neither"])
        for j, n in enumerate(names):
            for i, g in enumerate(groups):
                w.writerow(
                    [
                        n,
                        g,
                        *a[:, i, :, j].sum(0),
                        h[:, i, j].sum(),
                        (~a[:, i, :, j].any(1)).sum(),
                    ]
                )
    y = h[:, :, names.index("prior")].astype(int)
    report = {}
    idx = np.random.default_rng(32).integers(128, size=(20000, 128))
    for i, j in [(0, 2), (0, 3), (1, 2), (1, 3), (3, 2)]:
        d = y[:, i] - y[:, j]
        report[groups[i] + " minus " + groups[j]] = dict(
            delta=d.mean(),
            interval=np.quantile(d[idx].mean(1), [0.005, 0.995]).tolist(),
        )
    Path("summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
