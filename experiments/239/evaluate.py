from addition import np, Path, json
import sys


def outcomes(x):
    return (
        (x[:, 0, None] == x[:, 3, None])
        & (x[:, 4:8].reshape(-1, 2, 2) == x[:, None, 1:3]).all(2)
    ).reshape(10, 32, 2)


def bounds(d):
    rng = np.random.default_rng(23901)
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
        == json.loads(Path("../235/train_environment.json").read_text())["frozen"]
    )
    x = np.loadtxt("screen.csv", delimiter=",")
    assert x.shape == (320, 42) and np.isfinite(x).all()
    np.testing.assert_array_equal(x[:, :3], np.tile(x[:32, :3], (10, 1)))
    h = outcomes(x)
    d = h[:, :, 1].astype(int) - h[:, :, 0]
    rows = ["axis,index,intact,joint,rescue,harm,neutral,net"]
    for axis, v in [("operand", h.transpose(1, 0, 2)), ("block", h)]:
        for i, z in enumerate(v):
            a, b = z.T
            rows.append(
                ",".join(
                    map(
                        str,
                        [
                            axis,
                            i,
                            a.sum(),
                            b.sum(),
                            (b & ~a).sum(),
                            (a & ~b).sum(),
                            (a == b).sum(),
                            b.sum() - a.sum(),
                        ],
                    )
                )
            )
    r = (d > 0).any(0)
    l = (d < 0).any(0)
    g = d.mean(1)
    out = dict(
        hits=h.sum((0, 1)).tolist(),
        rescue=int((d > 0).sum()),
        harm=int((d < 0).sum()),
        rescue_only=int((r & ~l).sum()),
        harm_only=int((l & ~r).sum()),
        neutral_only=int((~r & ~l).sum()),
        reversals=int((r & l).sum()),
        gain=d.mean(),
        ci=bounds(d).tolist(),
        block_win=(g > 0).mean(),
        median=np.median(g),
        sd=g.std(ddof=1),
        minimum=g.min(),
        maximum=g.max(),
    )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
