from pathlib import Path
import sys, json
import numpy as np


def table(y):
    v = y.reshape(-1, 4)
    return 3 * v[:, 0].astype(int) + v[:, 1:].sum(1)


def report():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../227/environment.json").read_text())["frozen"]
    )
    rows = [
        "cell,intact,last,room,reachable,rescue,harm,net,wrong1,wrong2,wrong3,wrong4,wrong5,wrong6"
    ]
    room = []
    effects = []
    for i in range(4):
        x = np.loadtxt(f"cell{i}.csv", delimiter=",", dtype=int)
        assert x.shape == (192, 14)
        np.testing.assert_array_equal(x[:, 10], x[:, 12])
        digits = x[:, [0, 1, 2, 4, 5]]
        if i == 0:
            ref = digits
        np.testing.assert_array_equal(digits, ref)
        match = x[:, :6] == x[:, 6:12]
        a = match.all(1)
        b = match[:, :5].all(1) & (x[:, 5] == x[:, 13])
        errors = np.bincount(match[~a].argmin(1), minlength=6)
        r = match[:, :5].all(1) & ~a
        room.append(table(r))
        effects.append(table(b) - table(a))
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        i,
                        table(a).mean() / 6,
                        table(b).mean() / 6,
                        room[-1].mean() / 6,
                        r.sum(),
                        (b & ~a).sum(),
                        (a & ~b).sum(),
                        b.sum() - a.sum(),
                        *errors,
                    ],
                )
            )
        )
    d = np.column_stack(
        [room[i] - room[j] for i, j in [(2, 0), (3, 1), (1, 0), (3, 2)]]
    )
    idx = np.random.default_rng(22801).integers(48, size=(20000, 48))
    ci = np.quantile(d[idx].mean(1) / 6, [0.00625, 0.99375], axis=0)
    out = dict(
        maps=bool((ci[0, :2] > 0).all()),
        period=bool((ci[0, 2:] > 0).all()),
        contrasts=dict(
            zip(
                ["maps_slash", "maps_period", "period_arrow", "period_maps"],
                np.column_stack([d.mean(0) / 6, ci.T]).tolist(),
            )
        ),
        gain_ci=np.quantile(
            np.column_stack(effects)[idx].mean(1) / 6, [0.025, 0.975], axis=0
        ).T.tolist(),
    )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
