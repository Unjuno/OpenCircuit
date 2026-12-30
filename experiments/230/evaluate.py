from addition import np, json, Path
import sys


def report():
    for k in ("train", "val"):
        env = json.loads(Path(k + "_environment.json").read_text())
        assert (
            env["updated"] == 0
            and env["frozen"]
            == json.loads(Path("../229/environment.json").read_text())["frozen"]
        )
    g = np.loadtxt("gradient.csv", delimiter=",")
    pos, head = np.unravel_index(abs(g).argmax(), g.shape)
    lock = json.loads(Path("lock.json").read_text())
    assert lock[1] == [pos, head, 2 if g[pos, head] < 0 else 0]
    x = np.loadtxt("val.csv", delimiter=",", dtype=int)
    assert x.shape == (128, 14)
    pred = x[:, 4:].reshape(128, 5, 2)
    tens = (x[:, 0, None] == x[:, 3, None]) & (x[:, 1, None] == pred[:, :, 0])
    hit = tens & (x[:, 2, None] == pred[:, :, 1])
    for i, (p, h, v) in enumerate(lock):
        if p == 1:
            np.testing.assert_array_equal(tens[:, i], tens[:, 0])
    rows = ["method,correct,plain,carry,tens_correct,rescue,harm"]
    names = ["intact", "selected", "opposite", "random", "date"]
    for i, k in enumerate(names):
        a = hit[:, 0]
        b = hit[:, i]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        k,
                        b.sum(),
                        b[:64].sum(),
                        b[64:].sum(),
                        tens[:, i].sum(),
                        (b & ~a).sum(),
                        (~b & a).sum(),
                    ],
                )
            )
        )
    d = hit[:, 1, None].astype(int) - hit[:, [0, 2, 3, 4]]
    rng = np.random.default_rng(23002)
    sims = np.vstack(
        [
            sum(d[j + rng.integers(64, size=(250, 64))].mean(1) for j in (0, 64)) / 2
            for _ in range(80)
        ]
    )
    ci = np.quantile(sims, [0.025, 0.975], axis=0)
    out = dict(
        advance=bool((d.sum(0) > 0).all() and d[:, 0].sum() >= 4),
        contrasts=dict(
            zip(
                ["intact", "opposite", "random", "date"],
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
