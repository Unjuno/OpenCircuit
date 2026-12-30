import json, sys
from pathlib import Path
import numpy as np


def report():
    env = json.loads(Path("test_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][:1]
    )
    z = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=int)
    assert z.shape == (720, 9)
    assert (z[:, 6:8].reshape(240, 3, 2) == z[::3, None, 6:8]).all()
    assert (np.diff(np.sort(z[:, 8].reshape(240, 3)), axis=1) > 0).all()
    pred = z[:, 2:6]
    prefix = (z[:, :2] == z[:, 6:8]).all(1)
    em = (pred == z[:, 8, None]) & prefix[:, None]
    hits = em.reshape(240, 3, 4).sum(1)
    changes = (np.diff(pred.reshape(240, 3, 4), axis=1) != 0).any(1)
    names = ["donor", "mask5", "mask6", "mask7"]
    rows = [
        "method,em,groups_two_or_more,groups_three,variable_month,repeat_triple,rescue,harm"
    ]
    for i, name in enumerate(names):
        d = em[:, 2].astype(int) - em[:, i]
        repeats = (z[:, 0] == z[:, 1]) & (z[:, 0] == pred[:, i])
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        hits[:, i].sum(),
                        (hits[:, i] >= 2).sum(),
                        (hits[:, i] == 3).sum(),
                        changes[:, i].sum(),
                        repeats.sum(),
                        (d > 0).sum(),
                        (d < 0).sum(),
                    ],
                )
            )
        )
    draws = np.random.default_rng(19602).integers(240, size=(20000, 240))
    out = dict(prefix=int(prefix.sum()))
    passed = True
    for label, y in [("em", hits / 3), ("two", (hits >= 2).astype(float))]:
        out[label] = {}
        for i in [0, 1, 3]:
            d = y[:, 2] - y[:, i]
            ci = np.quantile(d[draws].mean(1), [0.025 / 6, 1 - 0.025 / 6])
            out[label][names[i]] = [d.mean(), *ci]
            if ci[0] <= 0:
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
