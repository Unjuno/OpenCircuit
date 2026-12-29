from pathlib import Path
import numpy as np
import json, time


def controls(f, old, new):
    mapping = np.array([0, 1, 4, 5, 6])
    ids = np.searchsorted(mapping, old)
    assert np.array_equal(mapping[ids], old)
    r = np.arange(len(ids))
    diff = f[:, 10] - f[r, 2 * ids]
    margin = f[:, 11] - f[r, 2 * ids + 1]
    n = (new == 7).reshape(-1, 8).sum(1)
    rank = np.argsort(-diff.reshape(-1, 8), axis=1, kind="stable").argsort(1)
    matched = (rank < n[:, None]).ravel()
    return np.column_stack(
        [np.where(b, 7, old) for b in [diff > 0, margin > 0, matched]]
    )


def main():
    start = time.monotonic()
    f = np.loadtxt(
        "../71/audit.csv", delimiter=",", skiprows=1537, usecols=range(16, 33)
    )
    old, new = np.loadtxt(
        "../71/choices.csv", skiprows=1, delimiter=",", usecols=(0, 1), dtype=int
    ).T
    np.savetxt(
        "choices.csv",
        controls(f, old, new),
        delimiter=",",
        fmt="%d",
        header="top,gap,matched",
        comments="",
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(numpy=np.__version__, seconds=time.monotonic() - start), indent=2
        )
    )


if __name__ == "__main__":
    main()
