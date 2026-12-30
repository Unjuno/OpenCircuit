from lock import lock, np, json, Path
import sys


def report():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"][0]
    )
    z = np.array(lock())
    np.testing.assert_array_equal(z, json.loads(Path("lock.json").read_text()))
    x = np.loadtxt("screen.csv", delimiter=",", dtype=int)
    prev = np.loadtxt("../236/actions.csv", delimiter=",", dtype=int)
    assert x.shape == (320, 12)
    np.testing.assert_array_equal(x[:, :3], prev[:, :3])
    np.testing.assert_array_equal(x[:, 3:6], prev[:, 18:21])
    hit = (x[:, 0, None] == x[:, 3, None]) & (
        x[:, 4:].reshape(320, 4, 2) == x[:, None, 1:3]
    ).all(2)
    a = hit[:, 0]
    names = ["base", "transfer", "native", "random"]
    rows = ["action,hits,em,plain,carry,rescue,harm"]
    for k, h in zip(names, hit.T):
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
                        (h & ~a).sum(),
                        (~h & a).sum(),
                    ],
                )
            )
        )
    d = hit[:, 1, None].astype(int) - hit[:, [0, 2, 3]]
    rng = np.random.default_rng(23701)
    sims = np.vstack(
        [
            sum(d[j + rng.integers(160, size=(250, 160))].mean(1) for j in (0, 160)) / 2
            for _ in range(80)
        ]
    )
    ci = np.quantile(sims, [0.025 / 3, 1 - 0.025 / 3], axis=0)
    out = dict(
        passed=bool((ci[0] > [0, -0.02, 0]).all()),
        shared_heads=int(((z[1] != 1) & (z[2] != 1)).sum()),
        instruct_hits=int((prev[:, 3:6] == prev[:, :3]).all(1).sum()),
        contrasts=dict(
            zip(
                ["base", "native", "random"],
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
