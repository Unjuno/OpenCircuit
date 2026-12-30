from lists import np, json, Path
import sys


def verify():
    for phase in ["train", "screen"]:
        e = json.loads(Path(phase + "_environment.json").read_text())
        assert (
            e["updated"] == 0
            and e["frozen"]
            == json.loads(Path("../27/environment.json").read_text())["frozen"][1]
        )
    lock = np.array(json.loads(Path("lock.json").read_text()))
    first = np.array(json.loads(Path("../251/lock.json").read_text()))[1]
    expected = np.ones((5, 3, 270))
    expected[:, 0] = first
    for j, g in enumerate(np.loadtxt("gradient.csv", delimiter=","), 1):
        ids = np.argsort(-abs(g), kind="stable")[:8]
        values = 1 - 0.25 * np.sign(g[ids])
        for arm in (j, 3):
            expected[arm, j, ids] = values
        expected[4, j, np.random.default_rng(25101).choice(270, 8, replace=False)] = (
            values
        )
    np.testing.assert_array_equal(lock, expected)


def read(prefix):
    return np.vstack(
        [
            np.loadtxt(prefix + k + ".csv", delimiter=",", dtype=int)
            for k in ["sort", "reverse"]
        ]
    )


def main():
    verify()
    x = read("screen_")
    np.testing.assert_array_equal(x[:, :10], read("train_"))
    p = x[:, 10:].reshape(96, 5, 8)
    prev = read("../251/screen_")
    np.testing.assert_array_equal(x[:, :10], prev[:, :10])
    np.testing.assert_array_equal(p[:, 0], prev[:, 18:26])
    assert (p[:, :, :3] == p[:, 0:1, :3]).all()
    assert (p[:, 1, :6] == p[:, 3, :6]).all()
    old = read("../245/").reshape(96, 4, 9)
    donor = (old[:, 1:] == old[:, :1]).all(2).any(1)
    h = (p == x[:, None, 1:9]).all(2) & (x[:, 9:10] == x[:, :1])
    rows = ["arm,sort,reverse,hits,rescue,harm,exclusive"]
    for name, a in zip(
        ["first", "second_added", "third_added", "all", "random_added"], h.T
    ):
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        a[:48].sum(),
                        a[48:].sum(),
                        a.sum(),
                        (a & ~h[:, 0]).sum(),
                        (~a & h[:, 0]).sum(),
                        (a & ~donor).sum(),
                    ],
                )
            )
        )
    passed = (
        h[:, 3].sum() >= 2 + max(h[:, 0].sum(), h[:, 4].sum())
        and (h[:, 3] & ~donor).sum() >= 2
    )
    delta = (h[:, 3].astype(int) - h[:, 0]).reshape(2, 48).mean(0)
    draws = np.random.default_rng(254).integers(48, size=(20000, 48))
    stats = dict(
        passed=bool(passed),
        oracle=int(h.any(1).sum()),
        all_minus_first_ci95=np.quantile(delta[draws].mean(1), [0.025, 0.975]).tolist(),
    )
    for f, s in {
        "summary.json": json.dumps(stats, indent=2),
        "results.csv": "\n".join(rows) + "\n",
    }.items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
    print(*rows, stats, sep="\n")


if __name__ == "__main__":
    main()
