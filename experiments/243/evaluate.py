from addition import np, Path, json
import sys


def report():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../242/environment.json").read_text())["frozen"]
    )
    x = np.loadtxt("../239/screen.csv", delimiter=",")
    z = np.loadtxt("../242/screen.csv", delimiter=",", dtype=int)
    u = np.loadtxt("screen.csv", delimiter=",", dtype=int)
    assert u.shape == (320, 4)
    np.testing.assert_array_equal(u[:, [0, 3]], z[:, [2, 5]])
    subset = (z[:, 1] == z[:, 4]) & (u[:, 0] != u[:, 3])
    assert (
        int(subset.sum())
        == json.loads(Path("../242/summary.json").read_text())[
            "changed_units_same_tens"
        ]
    )
    hit = (x[:, :2] == x[:, 3:5]).all(1)[:, None] & (u == x[:, 2, None])
    rows = ["arm,hits,rescue,harm,changed,reproduced,changed_outside_subset"]
    for i, k in enumerate(["intact", "key", "value", "both"]):
        h = hit[:, i]
        change = u[:, i] != u[:, 0]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        k,
                        h.sum(),
                        (h & ~hit[:, 0]).sum(),
                        (~h & hit[:, 0]).sum(),
                        change.sum(),
                        (u[subset, i] == u[subset, 3]).sum(),
                        (change & ~subset).sum(),
                    ],
                )
            )
        )
    rates = (u[subset, 1:3] == u[subset, 3, None]).mean(0)
    dominant = [
        k
        for i, k in enumerate(["key", "value"])
        if rates[i] >= 0.75 and rates[i] - rates[1 - i] >= 0.25
    ]
    a, b, c, d = hit.T
    out = dict(
        dominant=dominant,
        rates=rates.tolist(),
        subset=int(subset.sum()),
        interaction=int((d.astype(int) - b - c + a).sum()),
        both_reproduce=int((u[subset, 1:3] == u[subset, 3, None]).all(1).sum()),
        neither_reproduces=int((u[subset, 1:3] != u[subset, 3, None]).all(1).sum()),
    )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
