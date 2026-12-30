from addition import np, Path, json
import sys


def outcomes(x):
    return (
        (x[:, 0, None] == x[:, 3, None])
        & (x[:, 4:8].reshape(-1, 2, 2) == x[:, None, 1:3]).all(2)
    ).reshape(10, 32, 2)


def bounds(d):
    rng = np.random.default_rng(24101)
    sims = []
    for _ in range(40):
        i = rng.integers(10, size=(500, 10, 1))
        j = np.concatenate(
            [offset + rng.integers(16, size=(500, 1, 16)) for offset in [0, 16]], axis=2
        )
        sims.extend(d[i, j].mean((1, 2)))
    return np.quantile(sims, [0.025, 0.975], axis=0)


def report():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../239/environment.json").read_text())["frozen"]
    )
    raw = np.loadtxt("../239/screen.csv", delimiter=",")
    z = np.loadtxt("screen.csv", delimiter=",")
    assert z.shape == (320, 5) and np.isfinite(z).all()
    np.testing.assert_array_equal(z[:, [0, 1, 3]], raw[:, [3, 4, 6]])
    a, b = outcomes(raw).reshape(320, 2).T
    disagree = z[:, 1] != z[:, 3]
    take = disagree & (z[:, 4] > z[:, 2])
    gates = dict(
        never=np.zeros(320, bool),
        always=np.ones(320, bool),
        higher=take,
        inverse=disagree & ~take,
    )
    rows = ["policy,taken,hits,rescue,harm"]
    hits = {}
    for k, g in gates.items():
        h = np.where(g, b, a)
        hits[k] = h
        rows.append(
            ",".join(map(str, [k, g.sum(), h.sum(), (h & ~a).sum(), (~h & a).sum()]))
        )
    d = b.astype(int) - a
    expected = a.sum() + take.sum() * d[disagree].mean()
    ci = bounds((hits["higher"].astype(int) - a).reshape(10, 32))
    total = hits["higher"].sum()
    out = dict(
        advance=bool(
            total
            > max(expected, *[hits[k].sum() for k in ["never", "always", "inverse"]])
            and ci[0] > 0
        ),
        ci=ci.tolist(),
        disagree=int(disagree.sum()),
        random_hits=expected,
        unit_only_rescue=int(((d > 0) & ~disagree).sum()),
        unit_only_harm=int(((d < 0) & ~disagree).sum()),
    )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
