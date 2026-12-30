import itertools, json, sys
from pathlib import Path
import numpy as np


def assignment(p, y):
    hit = (p == y[:, :, None]).mean(1)
    null = np.mean(
        [
            (p == y[:, order, None]).mean(1)
            for order in itertools.permutations(range(3))
        ],
        axis=0,
    )
    return hit, null


def report():
    env = json.loads(Path("test_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][:1]
    )
    z = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=int)
    old = np.loadtxt("../196/test.csv", delimiter=",", skiprows=1, dtype=int)
    prefix = (old[:, :2] == old[:, 6:8]).all(1)
    np.testing.assert_array_equal(z[:, 6:], old[:, 6:])
    np.testing.assert_array_equal(z[:, :2], z[:, 6:8])
    np.testing.assert_array_equal(z[prefix], old[prefix])
    p = z[:, 2:6].reshape(240, 3, 4)
    y = z[:, 8].reshape(240, 3)
    hit, null = assignment(p, y)
    excess = hit - null
    names = ["donor", "mask5", "mask6", "mask7"]
    rows = ["method,correct,expected,excess_rate,variable_groups"]
    for i, name in enumerate(names):
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        round(hit[:, i].sum() * 3),
                        null[:, i].sum() * 3,
                        excess[:, i].mean(),
                        np.any(np.diff(p[:, :, i], axis=1), axis=1).sum(),
                    ],
                )
            )
        )
    out = {}
    draws = np.random.default_rng(19701).integers(240, size=(20000, 240))
    passed = True
    for i, name in enumerate(names):
        d = excess[:, 2] - (0 if i == 2 else excess[:, i])
        ci = np.quantile(d[draws].mean(1), [0.025 / 4, 1 - 0.025 / 4])
        out["vs_null" if i == 2 else "vs_" + name] = [d.mean(), *ci]
        if ci[0] <= 1e-12:
            passed = False
    out["passes"] = passed
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
