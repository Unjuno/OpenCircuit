from addition import np, json, Path
import sys


def report():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    lock = np.array(json.loads(Path("../235/lock.json").read_text()))
    assert ((lock != 1).sum(1) == [0, 8, 1, 8, 8]).all()
    x = np.loadtxt("actions.csv", delimiter=",", dtype=int)
    assert x.shape == (320, 24)
    pred = x[:, 3:].reshape(320, 7, 3)
    np.testing.assert_array_equal(pred[:, :5, 0], np.repeat(pred[:, 0:1, 0], 5, axis=1))
    correct = pred == x[:, None, :3]
    hit = correct.all(2)
    names = ["instruct", "joint", "one", "opposite", "random", "base", "average"]
    rows = ["method,hits,em,plain,carry,tens_correct,rescue,harm,net,unique_outputs"]
    a = hit[:, 0]
    for i, k in enumerate(names):
        h = hit[:, i]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        k,
                        h.sum(),
                        h.mean(),
                        h[:160].sum(),
                        h[160:].sum(),
                        correct[:, i, :2].all(1).sum(),
                        (h & ~a).sum(),
                        (~h & a).sum(),
                        h.sum() - a.sum(),
                        len(np.unique(pred[:, i], axis=0)),
                    ],
                )
            )
        )
    d = hit[:, 1, None].astype(int) - hit[:, [0, 2, 3, 4, 5, 6]]
    rng = np.random.default_rng(23602)
    sims = np.vstack(
        [
            sum(d[j + rng.integers(160, size=(250, 160))].mean(1) for j in (0, 160)) / 2
            for _ in range(80)
        ]
    )
    ci = np.quantile(sims, [0.025 / 6, 1 - 0.025 / 6], axis=0)
    missed = ~hit[:, [0, 5, 6]].any(1)
    out = dict(
        passed=bool((ci[0] > 0).all()),
        missed=int(missed.sum()),
        exclusive=int((hit[:, 1] & missed).sum()),
        contrasts=dict(
            zip(names[:1] + names[2:], np.column_stack([d.mean(0), ci.T]).tolist())
        ),
    )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
