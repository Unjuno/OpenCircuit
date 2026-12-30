import sys, csv, io, json
from pathlib import Path
import numpy as np


def main():
    a = np.loadtxt("../73/audit.csv", delimiter=",", skiprows=1, dtype=int)
    row, first, valid = np.loadtxt(
        "attribution.csv", delimiter=",", skiprows=1, dtype=int
    ).T
    target = np.tile([0, 2], 512)
    assert np.array_equal(row == target, a[:, 8]) and np.array_equal(
        first == target, a[:, 6]
    )
    assert np.all((row < 0) | ((row == first) & (valid == 1)))
    error = row != target
    other = error & (row >= 0)
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "query correct wrong_complete recombined outside_role first_wrong_row first_outside full_0 full_1 full_2".split()
    )
    for k, sel in [("first", target == 0), ("last", target == 2), ("all", target >= 0)]:
        w.writerow(
            [
                k,
                (sel & ~error).sum(),
                (sel & other).sum(),
                (sel & (row < 0) & (valid == 1)).sum(),
                (sel & (valid == 0)).sum(),
                (sel & (first >= 0) & (first != target)).sum(),
                (sel & (first < 0)).sum(),
                *[(sel & (row == i)).sum() for i in range(3)],
            ]
        )
    idx = np.random.default_rng(7501).integers(128, size=(20000, 128))
    total = lambda x: x.reshape(128, 8).sum(1)[idx].sum(1)
    ci = np.quantile(total(other) / total(error) - 0.5, [0.025, 0.975]).tolist()
    out = dict(
        wrong_fraction=float(other.sum() / error.sum()), excess_ci=ci, passed=ci[0] > 0
    )
    if "--save" in sys.argv:
        Path("summary.json").write_text(json.dumps(out, indent=2))
        Path("results.csv").write_text(f.getvalue())
    assert Path("results.csv").read_text() == f.getvalue()
    assert json.loads(Path("summary.json").read_text()) == out
    print(out)


if __name__ == "__main__":
    main()
