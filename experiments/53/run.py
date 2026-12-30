import json, time
from pathlib import Path
import numpy as np


def curve(gap, base, transfer):
    order = np.argsort(gap, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    partner = order ^ 1
    prior = np.where(rank[partner] < rank[order], base[partner], transfer[partner])
    delta = (base[order] - transfer[order]) * prior
    basehit = base.reshape(-1, 2).all(1)
    start = transfer.reshape(-1, 2).all(1)
    hits = np.r_[start.sum(), start.sum() + delta.cumsum()]
    lost = np.r_[
        (basehit & ~start).sum(),
        (basehit & ~start).sum() - (delta * basehit[order // 2]).cumsum(),
    ]
    g = gap[order]
    valid = np.r_[True, g[1:] != g[:-1], True]
    return np.column_stack(
        [np.r_[-1.0, g], len(g) - np.arange(len(g) + 1), hits, lost]
    )[valid]


def inputs():
    q = np.loadtxt("../49/choices.csv", delimiter=",", skiprows=1)
    a = np.loadtxt(
        "../49/audit.csv", delimiter=",", skiprows=385, usecols=(0, 6), dtype=int
    )
    assert a.shape == (512, 2)
    return q[:, 2] - q[:, 1], a[:, 0], a[:, 1]


def main():
    start = time.monotonic()
    cfg = json.loads(Path("config.yaml").read_text())
    rng = np.random.default_rng(cfg["seed"])
    g, b, t = inputs()
    rows = curve(g, b, t)
    np.savetxt(
        "results.csv",
        rows,
        delimiter=",",
        header="cutoff,transfers,paired,damage",
        comments="",
        fmt=["%.17g", "%d", "%d", "%d"],
    )
    hist = np.zeros(257, dtype=int)
    for i in range(cfg["permutations"]):
        shuffled = rng.permutation(g.reshape(-1, 2)).flatten()
        hist[int(curve(shuffled, b, t)[:, 2].max())] += 1
    Path("null.json").write_text(
        json.dumps({int(k): int(hist[k]) for k in np.flatnonzero(hist)}, indent=2)
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(seconds=time.monotonic() - start, numpy=np.__version__), indent=2
        )
    )


if __name__ == "__main__":
    main()
