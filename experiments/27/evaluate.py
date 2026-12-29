import csv, json
from pathlib import Path
import numpy as np


def select(val):
    return 7 if val[:, 7].sum() >= val[:, 3].sum() else 3


def paired(rows):
    return rows.reshape(-1, 2, 11).all(1)


def main():
    names = Path("audit.csv").read_text().splitlines()[0].split(",")
    rows = np.loadtxt("audit.csv", skiprows=1, dtype=int, delimiter=",")
    assert rows.shape == (1280, 11) and np.isin(rows, [0, 1]).all()
    rows = rows.astype(bool)
    validation = paired(rows[:256])
    i = select(validation)
    test = rows[256:]
    hits = paired(test)
    base = hits[:, 2]
    novel = ~hits[:, :3].any(1)
    y = hits[:, i]
    idx = np.random.default_rng(27).integers(128, size=(20000, 128))
    ci = {}
    for j in [0, 1, 2, i + 1, i + 2, i + 3]:
        d = (y.astype(int) - hits[:, j]).reshape(128, 4).mean(1)
        ci[names[j]] = np.quantile(d[idx].mean(1), [0.025 / 6, 1 - 0.025 / 6]).tolist()
    report = dict(
        validation=validation.sum(0).tolist(),
        selected=names[i],
        intervals=ci,
        eligible=int(novel.sum()),
        passed=bool((novel & y).any() and min(v[0] for v in ci.values()) > 0),
        beyond_all_controls=int(
            (novel & y & ~hits[:, [4, 5, 6, 8, 9, 10]].any(1)).sum()
        ),
        both_swap_oracle=int(hits[:, [2, 3, 7]].any(1).sum()),
    )
    Path("summary.json").write_text(json.dumps(report, indent=2))
    with open("results.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "path",
                "colon_comma",
                "colon_newline",
                "equals_comma",
                "equals_newline",
                "total",
                "first",
                "last",
                "rescue",
                "harm",
                "exclusive",
            ]
        )
        for j, r in enumerate(hits.T):
            w.writerow(
                [
                    names[j],
                    *r.reshape(128, 4).sum(0),
                    r.sum(),
                    test[::2, j].sum(),
                    test[1::2, j].sum(),
                    (r & ~base).sum(),
                    (base & ~r).sum(),
                    (r & novel).sum(),
                ]
            )


if __name__ == "__main__":
    main()
