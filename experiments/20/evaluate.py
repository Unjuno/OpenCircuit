import csv, json
from pathlib import Path
import numpy as np


def findings(h):
    eligible = ~h[:, :3].any(1)
    arms = h[:, 3:].reshape(len(h), 4, 4).any(2)
    exclusive = arms & eligible[:, None]
    counts = exclusive.sum(0)
    return dict(
        eligible=int(eligible.sum()),
        exclusive=counts.tolist(),
        intersection=(exclusive.astype(int).T @ exclusive.astype(int)).tolist(),
        centered_only=int((exclusive[:, 2] & ~exclusive[:, [0, 1, 3]].any(1)).sum()),
        passes=bool(counts[2] > max(counts[1], counts[3])),
    )


def main():
    names = Path("audit.csv").read_text().splitlines()[0].split(",")
    a = np.loadtxt("audit.csv", skiprows=1, delimiter=",", dtype=int)
    assert a.shape == (1024, 19) and np.isin(a, [0, 1]).all()
    report = {}
    with open("results.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "format",
                "first",
                "last",
                "path",
                "hits",
                "rescue",
                "harm",
                "exclusive",
                "lower",
                "upper",
            ]
        )
        idx = np.random.default_rng(19).integers(256, size=(20000, 256))
        for book, h in zip(["comma", "newline"], np.split(a.astype(bool), 2)):
            first = h[::2].sum(0)
            last = h[1::2].sum(0)
            h = h[::2] & h[1::2]
            report[book] = findings(h)
            report[book]["passes"] &= bool(
                report[book]["exclusive"][2] >= 2 and h[:, :2].any()
            )
            report[book]["native_paired"] = h[:, :2].sum(0).tolist()
            base = h[:, 2]
            for j, (name, y) in enumerate(zip(names, h.T)):
                diff = y.astype(int) - base
                boot = diff[idx].mean(1)
                writer.writerow(
                    [
                        book,
                        first[j],
                        last[j],
                        name,
                        y.sum(),
                        (y & ~base).sum(),
                        (base & ~y).sum(),
                        (y & ~h[:, :3].any(1)).sum(),
                        *np.quantile(boot, [0.025 / 36, 1 - 0.025 / 36]),
                    ]
                )
    report["advance"] = all(d["passes"] for d in report.values())
    Path("summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
