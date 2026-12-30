from pathlib import Path
import numpy as np
import sys, json


def report():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../223/environment.json").read_text())["frozen"]
    )
    x = np.loadtxt("../223/branches.csv", delimiter=",", max_rows=512)
    y = np.loadtxt("timing.csv", delimiter=",", dtype=int)
    assert y.shape == (512, 8)
    np.testing.assert_array_equal(y[:, [0, 1, 6, 7]], x[:, 10:14])
    np.testing.assert_array_equal(y[:, [0, 2]], y[:, [4, 6]])
    prefix = (x[:, :4] == x[:, 6:10]).all(1)
    month = y.reshape(512, 4, 2) == x[:, None, 4:6]
    hit = month.all(2) & prefix[:, None]
    counts = hit.reshape(128, 4, 4)
    lookup = counts[:, 0].sum(0)
    crossed = counts[:, 1:].sum((0, 1))
    rates = (counts[:, 0] + counts[:, 1:].mean(1)) / 2
    utility = 3 * lookup + crossed
    best = 2 if utility[2] >= utility[1] else 1
    names = ["neither", "first", "last", "both"]
    rows = [
        "action,lookup,cross,balanced,rescue,harm,first_digit_error,second_digit_error"
    ]
    for i, k in enumerate(names):
        h = hit[:, i]
        first = prefix & month[:, i, 0]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        k,
                        lookup[i],
                        crossed[i],
                        rates[:, i].mean(),
                        (h & ~hit[:, 0]).sum(),
                        (~h & hit[:, 0]).sum(),
                        (prefix & ~first).sum(),
                        (first & ~h).sum(),
                    ],
                )
            )
        )
    delta = np.column_stack(
        [
            rates[:, best] - rates[:, 0],
            rates[:, best] - rates[:, 3],
            rates[:, 3] - rates[:, 1] - rates[:, 2] + rates[:, 0],
        ]
    )
    rng = np.random.default_rng(22401)
    ci = np.quantile(
        delta[rng.integers(128, size=(20000, 128))].mean(1), [0.025, 0.975], axis=0
    )
    out = dict(
        selected=names[best],
        advance=bool(
            utility[best] > max(utility[0], utility[3])
            and lookup[best] >= lookup[0] - 2
        ),
        contrasts=dict(
            zip(
                ["neither", "both", "interaction"],
                np.column_stack([delta.mean(0), ci.T]).tolist(),
            )
        ),
    )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
