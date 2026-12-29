from pathlib import Path
import json, csv, io, sys
import numpy as np


def decompose(u, p, m):
    return (p - m) / 2, u - (p + m) / 2


def main():
    c = json.loads(Path("config.yaml").read_text())
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../11/environment.json").read_text())[
            "frozen_before_and_after"
        ]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1).reshape(3, 2, 16, 16, 9)
    assert np.isfinite(a).all()
    b, plus, minus, u, p, m, penalty, norm, high = np.moveaxis(a, -1, 0)
    expected = (-norm).argsort(axis=-1, kind="stable").argsort(-1) < 4
    assert np.array_equal(high, expected)
    direction, even = decompose(u, p, m)
    assert np.max(abs(even - penalty)) < 1e-10 and penalty.min() > -1e-10
    q = expected

    def avg(z, mask):
        return (z * mask).sum(-1) / mask.sum(-1)

    stats = {}
    rng = np.random.default_rng(c["seed"])
    idx = rng.integers(16, size=(2, 20000, 16))
    for name, x in [
        ("minus_gain", avg(m - u, q)),
        ("minus_advantage", avg(m - p, q)),
        ("penalty_gap", avg(even, q) - avg(even, ~q)),
    ]:
        blocks = x.mean(0)
        draws = np.stack([blocks[i][idx[i]] for i in range(2)]).mean((0, 2))
        stats[name] = dict(
            mean=x.mean(), ci=np.quantile(draws, [0.025 / 3, 1 - 0.025 / 3]).tolist()
        )
    out = dict(
        contrasts=stats,
        reversal=all(stats[k]["ci"][0] > 0 for k in ["minus_gain", "minus_advantage"]),
        penalty_gap=stats["penalty_gap"]["ci"][0] > 0,
    )
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "book stratum n anchor_hits plus_hits minus_hits plus_gain minus_gain direction penalty".split()
    )
    for book, mask in [
        (
            c["books"][0],
            np.broadcast_to(np.array([True, False])[None, :, None, None], q.shape),
        ),
        (
            c["books"][1],
            np.broadcast_to(np.array([False, True])[None, :, None, None], q.shape),
        ),
        ("all", np.ones_like(q)),
    ]:
        for name, group in [("high", q), ("low", ~q)]:
            chosen = mask & group
            w.writerow(
                [
                    book,
                    name,
                    chosen.sum(),
                    *[int(y[chosen].sum()) for y in [b, plus, minus]],
                    *[y[chosen].mean() for y in [p - u, m - u, direction, even]],
                ]
            )
    if "--save" in sys.argv:
        Path("results.csv").write_text(f.getvalue())
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert Path("results.csv").read_text() == f.getvalue()
    assert json.loads(Path("summary.json").read_text()) == out
    print(out)


if __name__ == "__main__":
    main()
