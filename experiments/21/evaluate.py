import csv, json
from pathlib import Path
import numpy as np


def interval(diff, idx):
    return np.quantile(diff[idx].mean(1), [0.025 / 14, 1 - 0.025 / 14]).tolist()


def main():
    names = Path("audit.csv").read_text().splitlines()[0].split(",")
    a = np.loadtxt("audit.csv", skiprows=1, delimiter=",", dtype=int)
    assert a.shape == (1024, 8) and np.isin(a, [0, 1]).all()
    idx = np.random.default_rng(21).integers(256, size=(20000, 256))
    report = {}
    with open("results.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            ["format", "path", "first", "last", "paired", "rescue", "harm", "exclusive"]
        )
        for name, x in zip(["comma", "newline"], np.split(a.astype(bool), 2)):
            h = x[::2] & x[1::2]
            base = h[:, 2]
            novel = ~h[:, :3].any(1)
            ci = {}
            for i, y in enumerate(h.T):
                w.writerow(
                    [
                        name,
                        names[i],
                        x[::2, i].sum(),
                        x[1::2, i].sum(),
                        y.sum(),
                        (y & ~base).sum(),
                        (~y & base).sum(),
                        (y & novel).sum(),
                    ]
                )
                if i < 7:
                    ci[names[i]] = interval(h[:, 7].astype(int) - y, idx)
            report[name] = dict(
                intervals=ci,
                eligible=int(novel.sum()),
                beyond_all=int((h[:, 7] & ~h[:, :7].any(1)).sum()),
                passed=bool(
                    (novel & h[:, 7]).any() and min(v[0] for v in ci.values()) > 0
                ),
            )
    Path("summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
