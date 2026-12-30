from addition import Path, np, json
import sys


def report():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    x = np.loadtxt("actions.csv", delimiter=",", dtype=int)
    prior = np.loadtxt("../233/actions.csv", delimiter=",", dtype=int)
    assert x.shape == (96, 12)
    np.testing.assert_array_equal(x[:, :3], prior[:, :3])
    np.testing.assert_array_equal(x[:, 3:6], prior[:, 6:9])
    assert (x[:, 3] == x[:, 0]).all()
    names = [
        "base",
        "instruct",
        "average",
        "early",
        "early_perm",
        "middle",
        "middle_perm",
        "late",
        "late_perm",
    ]
    pred = np.concatenate(
        [
            prior[:, 3:12].reshape(96, 3, 3),
            np.stack([x[:, [3, 4, i]] for i in range(6, 12)], axis=1),
        ],
        axis=1,
    )
    h = (pred == x[:, None, :3]).all(2)
    missed = ~h[:, :3].any(1)
    a = h[:, 1]
    rows = ["arm,hits,plain,carry,rescue,harm,exclusive,unique,max_share"]
    for j, k in enumerate(names):
        y = h[:, j]
        counts = np.unique(pred[:, j], axis=0, return_counts=True)[1]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        k,
                        y.sum(),
                        y[:48].sum(),
                        y[48:].sum(),
                        (y & ~a).sum(),
                        (a & ~y).sum(),
                        (y & missed).sum(),
                        len(counts),
                        counts.max() / 96,
                    ],
                )
            )
        )
    best = max([3, 5, 7], key=lambda i: h[:, i].sum())
    diff = h[:, best, None].astype(int) - h[:, [0, 1, 2, best + 1]]
    rng = np.random.default_rng(24402)
    sims = (
        sum(diff[j + rng.integers(48, size=(20000, 48))].mean(1) for j in [0, 48]) / 2
    )
    ci = np.quantile(sims, [0.025, 0.975], axis=0)
    out = dict(
        selected=names[best],
        advance=bool((diff.sum(0) >= 2).all() and (h[:, best] & missed).any()),
        reachable=int(((x[:, 4] == x[:, 1]) & ~a).sum()),
        contrasts=dict(
            zip(
                names[:3] + ["permuted"], np.column_stack([diff.mean(0), ci.T]).tolist()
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
