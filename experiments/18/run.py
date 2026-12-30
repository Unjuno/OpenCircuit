from pathlib import Path
import numpy as np
import csv


def count(ok, same):
    base = ok[:, 2]
    arms = ok[:, 3:7]
    rescue = (~base[:, None]) & arms
    harm = base[:, None] & ~arms
    first = (rescue & ~same).any(1)
    second = (rescue & same).any(1)
    assert not (first & second).any()
    assert not (base[:, None] & arms & ~same).any()
    return [
        first.sum(),
        second.sum(),
        (harm & ~same).any(1).sum(),
        (harm & same).any(1).sum(),
        harm.any(1).sum(),
    ]


def main():
    h = np.loadtxt("../17/audit.csv", delimiter=",", skiprows=1, dtype=int).astype(bool)
    path = Path("../17/features.npz")
    if path.exists():
        same = np.load(path)["x"][:, 3:7, 2].astype(bool)
        np.savetxt("agreement.csv", same, fmt="%d", delimiter=",")
    else:
        same = np.loadtxt("agreement.csv", delimiter=",", dtype=int).astype(bool)
    assert same.shape == (2560, 4)
    with open("results.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "book",
                "rescue_first",
                "rescue_second",
                "harm_first",
                "harm_second",
                "harm_union",
            ]
        )
        for book, r in [
            (1260, slice(1024)),
            (345, slice(1024, 1536)),
            (76, slice(1536, None)),
        ]:
            w.writerow([book, *count(h[r], same[r])])


if __name__ == "__main__":
    main()
