import sys, runpy, numpy as np

sys.path.insert(0, "../30")
from vocabulary import replace

sys.path.insert(0, "../23")
import tables

generate = tables.crossed


def fresh():
    rows = generate(31)[:1024]
    old = rows.reshape(128, 4, 2, 19)[:, 0].copy()
    seen = set(map(tuple, old[:, 0, :15]))
    for seed in (23, 25, 26, 30):
        assert seen.isdisjoint(map(tuple, generate(seed)[::8, :15]))
    both = replace(rows.copy(), np.vstack([tables.data(20), tables.data(22)])).reshape(
        128, 4, 2, 19
    )[:, 0]
    key = old.copy()
    key[:, :, [0, 5, 10, 15]] = both[:, :, [0, 5, 10, 15]]
    val = both.copy()
    val[:, :, [0, 5, 10, 15]] = old[:, :, [0, 5, 10, 15]]
    assert np.array_equal(old[:, :, 17:], key[:, :, 17:])
    assert np.array_equal(val[:, :, 17:], both[:, :, 17:])
    return np.stack([old, key, val, both], 1).reshape(-1, 19)


if __name__ == "__main__":
    tables.crossed = fresh
    runpy.run_path("../23/run.py", run_name="__main__")
