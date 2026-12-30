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
    assert z.shape == (1440, 13)
    ok = (z[:, :2] == z[:, 6:8]).all(1)
    np.testing.assert_array_equal(z[ok, 2:6], z[ok, 9:])
    em = ((z[:, 2:6] == z[:, 8, None]) & ok[:, None]).reshape(480, 3, 4)
    forced = z[:, 9:].reshape(480, 3, 4)
    hit, null = assignment(forced, z[:, 8].reshape(480, 3))
    excess = hit - null
    names = ["donor", "mask5", "mask6", "mask7"]
    rows = [
        "method,em,rescue,harm,two_or_more,three,forced_hits,expected,excess,variable"
    ]
    draws = np.random.default_rng(19802).integers(480, size=(20000, 480))
    out = dict(prefix=int(ok.sum()))
    passed = True
    for i, name in enumerate(names):
        h = em[:, :, i]
        d = em[:, :, 2].astype(int) - h
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        h.sum(),
                        (d > 0).sum(),
                        (d < 0).sum(),
                        (h.sum(1) >= 2).sum(),
                        h.all(1).sum(),
                        round(hit[:, i].sum() * 3),
                        null[:, i].sum() * 3,
                        excess[:, i].mean(),
                        np.any(np.diff(forced[:, :, i], axis=1), axis=1).sum(),
                    ],
                )
            )
        )
        for key, y in [("em", em.mean(1)), ("excess", excess)]:
            if i == 2 and key == "em":
                continue
            diff = y[:, 2] - (0 if i == 2 else y[:, i])
            ci = np.quantile(diff[draws].mean(1), [0.025 / 7, 1 - 0.025 / 7])
            out[key + "_vs_" + ("null" if i == 2 else name)] = [diff.mean(), *ci]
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
