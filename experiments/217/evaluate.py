import sys, json
from pathlib import Path
import numpy as np

sys.path.insert(0, "../212")
from dates import tables
from fit import score


def report():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../211/environment.json").read_text())["frozen"]
    )
    x = np.loadtxt("pair_test.csv", delimiter=",")
    assert x.shape == (1920, 27)
    models = json.loads(Path("../211/lock.json").read_text())["models"]
    g = score(x[:, 7:25], models, "A") >= models["A"]["threshold"]
    data = tables(json.loads(Path("config.yaml").read_text()))
    parser = np.array(
        [
            q[-8:-3] not in [l[:5] for l in q.splitlines()[:-1]]
            for group in data["pair_test"]
            for q, _ in group
        ]
    )
    np.testing.assert_array_equal(parser, np.arange(len(x)) % 4 != 0)
    a, b, c, d = (
        (x[:, :2] == x[:, 3:5]).all(1)[:, None]
        & (x[:, [5, 6, 25, 26]] == x[:, 2, None])
    ).T
    hits = dict(
        intact=a,
        mask=b,
        invert=c,
        pair=d,
        A_mask=np.where(g, b, a),
        A_pair=np.where(g, d, a),
        parser_mask=np.where(parser, b, a),
        parser_pair=np.where(parser, d, a),
    )
    rows = ["policy,lookup,cross,balanced,rescue,harm"]
    rates = {}
    for k, y in hits.items():
        rates[k] = (y[::4] + y.reshape(-1, 4)[:, 1:].mean(1)) / 2
        rows.append(
            f"{k},{y[~parser].sum()},{y[parser].sum()},{rates[k].mean()},{sum(y & ~a)},{sum(~y & a)}"
        )
    names = ["A_mask", "intact", "parser_mask"]
    diff = np.column_stack(
        [rates["A_pair"] - rates[k] for k in names]
        + [hits["A_pair"][::4].astype(int) - a[::4]]
    )
    rng = np.random.default_rng(21701)
    sims = np.vstack(
        [diff[rng.integers(480, size=(250, 480))].mean(1) for _ in range(80)]
    )
    ci = np.quantile(sims, [0.00625, 0.99375], axis=0)
    out = dict(
        passed=bool((ci[0] > [0, 0, 0, -0.05]).all()),
        contrasts=dict(
            zip(names + ["lookup"], np.column_stack([diff.mean(0), ci.T]).tolist())
        ),
        cross_interaction=int((d.astype(int) - b - c + a)[parser].sum()),
        exclusive_cross=int((d & ~a & ~b & ~c & parser).sum()),
    )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
