import sys, json
from pathlib import Path
import numpy as np

sys.path.insert(0, "../212")
from fit import policies
from evaluate_helpers import balanced


def report():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../212/environment.json").read_text())["frozen"]
    )
    x = np.loadtxt("event_test.csv", delimiter=",")
    old = np.loadtxt("../212/event_test.csv", delimiter=",")
    assert x.shape == (1920, 9)
    np.testing.assert_array_equal(old[:, :3], x[:, :3])
    g = policies(
        old[:, 7:], json.loads(Path("../211/lock.json").read_text())["models"]
    )["A"]
    prefix = (old[:, :2] == old[:, 3:5]).all(1)
    intact, mask = (prefix[:, None] & (old[:, 5:7] == old[:, 2, None])).T
    h = {
        "14M": intact,
        "70M": (x[:, :3] == x[:, 3:6]).all(1),
        "average": (x[:, :3] == x[:, 6:]).all(1),
    }
    new = np.where(g, mask, intact)
    exclusive = new & ~np.any(list(h.values()), axis=0)
    d = np.column_stack([balanced(new) - balanced(y) for y in h.values()])
    rng = np.random.default_rng(21301)
    sims = np.vstack([d[rng.integers(480, size=(250, 480))].mean(1) for _ in range(80)])
    ci = np.quantile(sims, [0.025 / 3, 1 - 0.025 / 3], axis=0)
    out = dict(
        passed=bool((ci[0] > 0).all()),
        exclusive=int(exclusive.sum()),
        contrasts=dict(zip(h, np.column_stack([d.mean(0), ci.T]).tolist())),
    )
    rows = ["policy,lookup,cross,balanced,rescued_by_A,lost_by_A"]
    for k, y in dict(**h, A=new, oracle=intact | mask, prefix=prefix).items():
        rows.append(
            f"{k},{y[::4].sum()},{y.sum() - y[::4].sum()},{balanced(y).mean()},{sum(new & ~y)},{sum(y & ~new)}"
        )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
