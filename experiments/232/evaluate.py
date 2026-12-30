from addition import np, json, Path
import sys


def report():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../231/environment.json").read_text())["frozen"]
    )
    x = np.loadtxt("sweep.csv", delimiter=",", dtype=int)
    assert x.shape == (96, 12)
    np.testing.assert_array_equal(
        x[:, :6], np.loadtxt("../230/train.csv", delimiter=",")
    )
    np.testing.assert_array_equal(
        x[:, 6:8], np.loadtxt("../231/sweep.csv", delimiter=",")[:, 5:7]
    )
    np.testing.assert_array_equal(x[:, [4, 6]], x[:, [8, 10]])
    h = (x[:, 0, None] == x[:, 3, None]) & (
        x[:, None, 1:3] == x[:, 4:].reshape(96, 4, 2)
    ).all(2)
    a, b, c, d = h.T
    rows = ["action,hits,plain,carry,rescue,harm,carry_harm"]
    for k, v in zip(["intact", "tens", "units", "both"], h.T):
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        k,
                        v.sum(),
                        v[:48].sum(),
                        v[48:].sum(),
                        (v & ~a).sum(),
                        (~v & a).sum(),
                        (~v & a)[48:].sum(),
                    ],
                )
            )
        )
    z = np.column_stack([d[:, None].astype(int) - h[:, :3], d.astype(int) - b - c + a])
    rng = np.random.default_rng(23201)
    sims = sum(z[j + rng.integers(48, size=(20000, 48))].mean(1) for j in [0, 48]) / 2
    ci = np.quantile(sims, [0.025, 0.975], axis=0)
    exclusive = int((d & ~a & ~b & ~c).sum())
    out = dict(
        advance=bool(exclusive and (z.sum(0) > 0).all()),
        exclusive=exclusive,
        contrasts=dict(
            zip(
                ["intact", "tens", "units", "interaction"],
                np.column_stack([z.mean(0), ci.T]).tolist(),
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
