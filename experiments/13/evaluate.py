import numpy as np
import json, csv
from pathlib import Path


def summarize(a):
    novel = ~a[:, :3].any(1)
    t = a[:, 3::3]
    controls = a[:, 4::3] | a[:, 5::3]
    new = novel & t.any(1)
    return dict(
        eligible=int(novel.sum()),
        exclusive=int(new.sum()),
        beyond_controls=int((new & ~controls.any(1)).sum()),
        duplicate_exclusive=int((new & (t.sum(1) > 1)).sum()),
        oracle=int((a[:, 2] | t.any(1)).sum()),
        control_oracle=int((a[:, 2] | controls.any(1)).sum()),
    )


def main():
    names = Path("audit.csv").read_text().splitlines()[0].split(",")
    a = np.loadtxt("audit.csv", skiprows=1, delimiter=",", dtype=int)
    assert a.shape == (1024, 15) and np.isin(a, [0, 1]).all()
    report = {}
    with open("results.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["book", "path", "hits", "rescue", "harm", "exclusive", "lower", "upper"]
        )
        for book, h in zip(["1661", "98"], np.split(a.astype(bool), 2)):
            report[book] = summarize(h)
            base = h[:, 2]
            idx = np.random.default_rng(13).integers(16, size=(20000, 16))
            for name, y in zip(names, h.T):
                diff = y.astype(int) - base
                boot = diff.reshape(16, 32).mean(1)[idx].mean(1)
                writer.writerow(
                    [
                        book,
                        name,
                        y.sum(),
                        (y & ~base).sum(),
                        (base & ~y).sum(),
                        (y & ~h[:, :3].any(1)).sum(),
                        *np.quantile(boot, [0.025 / 28, 1 - 0.025 / 28]),
                    ]
                )
    report["advance"] = all(
        d["exclusive"] >= 2 and d["beyond_controls"] >= 1 for d in report.values()
    )
    Path("summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
