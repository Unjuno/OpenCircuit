from addition import np, Path, json
import sys


def outcomes(x):
    return (
        (x[:, 0, None] == x[:, 3, None])
        & (x[:, 4:8].reshape(-1, 2, 2) == x[:, None, 1:3]).all(2)
    ).reshape(10, 32, 2)


def bounds(d):
    rng = np.random.default_rng(24201)
    sims = []
    for _ in range(40):
        i = rng.integers(10, size=(500, 10, 1))
        j = np.concatenate(
            [offset + rng.integers(16, size=(500, 1, 16)) for offset in [0, 16]], axis=2
        )
        sims.extend(d[i, j].mean((1, 2)))
    return np.quantile(sims, [0.0125, 0.9875], axis=0)


def report():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../239/environment.json").read_text())["frozen"]
    )
    raw = np.loadtxt("../239/screen.csv", delimiter=",")
    z = np.loadtxt("screen.csv", delimiter=",", dtype=int)
    assert z.shape == (320, 7)
    np.testing.assert_array_equal(z[:, [0, 1, 2, 4, 6]], raw[:, 3:8])
    same = z[:, 1] == z[:, 4]
    np.testing.assert_array_equal(z[same, 2], z[same, 3])
    np.testing.assert_array_equal(z[same, 5], z[same, 6])
    space = z[:, 0] == raw[:, 0]

    def hit(t, u):
        return space & (z[:, t] == raw[:, 1]) & (z[:, u] == raw[:, 2])

    a, b, c, d = hit(1, 2), hit(4, 3), hit(1, 5), hit(4, 6)
    names = ["intact", "token_only", "cache_only", "joint"]
    rows = ["arm,hits,rescue,harm,exclusive"]
    for k, h in zip(names, [a, b, c, d]):
        rows.append(
            ",".join(
                map(
                    str,
                    [k, h.sum(), (h & ~a).sum(), (~h & a).sum(), (h & ~a & ~d).sum()],
                )
            )
        )
    delta = np.column_stack(
        [
            b.astype(int) - a,
            c.astype(int) - a,
            d.astype(int) - a,
            d.astype(int) - b - c + a,
        ]
    )
    ci = bounds(delta.reshape(10, 32, 4))
    out = dict(
        changed_units_same_tens=int((same & (z[:, 2] != z[:, 6])).sum()),
        advance=[
            k
            for i, (k, h) in enumerate(zip(names[1:3], [b, c]))
            if h.sum() >= max(a.sum(), d.sum()) + 4 and ci[0, i] > 0
        ],
        contrasts=dict(
            zip(
                names[1:] + ["interaction"],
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
