from pathlib import Path
import json, itertools, sys
import numpy as np


def load(n):
    path = Path("../" + str(n))
    d = {
        tuple(r): s
        for r, s in json.loads((path / "SmolLM2-135M-Instruct.json").read_text())
    }
    raw = np.vstack(
        [
            np.loadtxt(path / (op + ".csv"), delimiter=",", dtype=int)
            for op in ["sort", "reverse"]
        ]
    ).reshape(180, -1, 9)
    return np.array([[d[tuple(r)] for r in row] for row in raw])


def assemble():
    panels = []
    for n in json.loads(Path("config.yaml").read_text())["splits"]:
        a = load(n)
        if n == 259:
            extra = load(261)
            np.testing.assert_array_equal(a[:, [0, 4]], extra[:, :2])
            a = np.column_stack([a[:, :5], extra[:, 2:]])
        panels.append(a.reshape(2, 90, 7))
    return np.concatenate(panels, axis=1)


def recover(a):
    inputs = [tuple(json.loads(y)[::-1]) for y in a[1, :, 0]]
    assert sorted(inputs) == [
        x for x in itertools.product(range(10), repeat=3) if len(set(x)) == 2
    ]
    assert all(str(sorted(row)) == gold for row, gold in zip(inputs, a[0, :, 0]))
    for i in range(0, 270, 3):
        assert len({tuple(sorted(row)) for row in inputs[i : i + 3]}) == 1
    repeated = np.array([max(row, key=row.count) for row in inputs])
    return np.array([str(list(row)) for row in inputs]), repeated
