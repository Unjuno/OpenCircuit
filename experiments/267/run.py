import sys, json
from pathlib import Path
import numpy as np


def compare(h):
    joint = h[:, :, 4]
    controls = h[:, :, [3, 5]]
    rescue = joint & ~controls.any(2)
    loss = ~joint & controls.all(2)
    exclusive = joint & ~np.delete(h, 4, axis=2).any(2)
    return np.column_stack(
        [rescue.T, rescue.all(0), loss.all(0), exclusive.all(0), joint.all(0)]
    )


def load():
    def read(n):
        root = Path("../" + str(n))
        d = {
            tuple(k): v
            for k, v in json.loads((root / "SmolLM2-135M-Instruct.json").read_text())
        }
        a = np.vstack(
            [
                np.loadtxt(root / (op + ".csv"), delimiter=",", dtype=int)
                for op in ("sort", "reverse")
            ]
        ).reshape(180, -1, 9)
        return np.array([[d[tuple(r)] for r in row] for row in a])

    a, b, c = map(read, [259, 261, 266])
    np.testing.assert_equal(a[:, 0], b[:, 0])
    np.testing.assert_equal(a[:, 0], c[:, 0])
    inputs = np.array([str(json.loads(y)[::-1]) for y in a[90:, 0]] * 2)
    p = np.stack([np.column_stack([a[:, 1:5], b[:, 2:]]), c[:, 1:]])
    return compare(p == a[:, 0][None, :, None])[inputs != a[:, 0]].reshape(2, 60, 6)
