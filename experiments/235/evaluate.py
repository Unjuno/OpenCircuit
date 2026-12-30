from addition import np, Path, json
import sys


def report():
    for k in ["train", "screen"]:
        env = json.loads(Path(k + "_environment.json").read_text())
        assert (
            env["updated"] == 0
            and env["frozen"]
            == json.loads(Path("../27/environment.json").read_text())["frozen"][1]
        )
    g = np.loadtxt("gradient.csv", delimiter=",")
    z = np.array(json.loads(Path("lock.json").read_text()))
    ids = np.argsort(-abs(g), kind="stable")[:8]
    expected = np.ones((5, 270))
    shift = -np.sign(g[ids]) * 0.25
    expected[1, ids] = 1 + shift
    expected[2, ids[0]] = 1 + shift[0]
    expected[3, ids] = 1 - shift
    expected[4, np.random.default_rng(23501).choice(270, 8, replace=False)] = 1 + shift
    np.testing.assert_array_equal(z, expected)
    x = np.loadtxt("screen.csv", delimiter=",", dtype=int)
    assert x.shape == (96, 14)
    np.testing.assert_array_equal(x[:, :4], np.loadtxt("train.csv", delimiter=","))
    np.testing.assert_array_equal(
        x[:, 3:6], np.loadtxt("../233/actions.csv", delimiter=",")[:, 6:9]
    )
    p = x[:, 4:].reshape(96, 5, 2)
    tens = (x[:, 0, None] == x[:, 3, None]) & (p[:, :, 0] == x[:, 1, None])
    hits = tens & (p[:, :, 1] == x[:, 2, None])
    rows = ["method,correct,plain,carry,tens_correct,rescue,harm"]
    names = ["intact", "joint", "one", "opposite", "random"]
    for i, k in enumerate(names):
        h = hits[:, i]
        a = hits[:, 0]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        k,
                        h.sum(),
                        h[:48].sum(),
                        h[48:].sum(),
                        tens[:, i].sum(),
                        (h & ~a).sum(),
                        (~h & a).sum(),
                    ],
                )
            )
        )
    d = hits[:, 1, None].astype(int) - hits[:, [0, 2, 3, 4]]
    rng = np.random.default_rng(23502)
    sims = sum(d[j + rng.integers(48, size=(20000, 48))].mean(1) for j in [0, 48]) / 2
    ci = np.quantile(sims, [0.025, 0.975], axis=0)
    out = dict(
        advance=bool(
            d[:, 0].sum() >= 4 and (d.sum(0) > 0).all() and d[48:, 0].sum() >= 0
        ),
        indices=ids.tolist(),
        contrasts=dict(
            zip(
                ["intact", "one", "opposite", "random"],
                np.column_stack([d.mean(0), ci.T]).tolist(),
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
