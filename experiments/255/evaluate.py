from lists import np, json, Path
import sys


def read(prefix):
    return np.vstack(
        [
            np.loadtxt(prefix + k + ".csv", delimiter=",", dtype=int)
            for k in ["sort", "reverse"]
        ]
    )


def main():
    e = json.loads(Path("screen_environment.json").read_text())
    assert (
        e["updated"] == 0
        and e["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"][0]
    )
    x = read("screen_")
    p = x[:, 10:].reshape(96, 5, 8)
    prev = read("../254/screen_")
    np.testing.assert_array_equal(x[:, :9], prev[:, :9])
    other = (prev[:, 34:42] == prev[:, 1:9]).all(1) & (prev[:, 9] == prev[:, 0])
    assert (p[:, :, :3] == p[:, 0:1, :3]).all()
    assert (p[:, 1, :6] == p[:, 3, :6]).all()
    old = read("../245/").reshape(96, 4, 9)
    np.testing.assert_array_equal(x[:, :9], old[:, 0])
    base = (old[:, 0] == old[:, 1]).all(1)
    baseline = (old[:, 1:] == old[:, :1]).all(2)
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
                        (a & ~base).sum(),
                        (~a & base).sum(),
                        (a & ~donor).sum(),
                    ],
                )
            )
        )
    passed = (
        h[:, 3].sum() >= 2 + max(baseline.sum(0).max(), h[:, 4].sum())
        and (h[:, 3] & ~donor).sum() >= 2
    )
    delta = (h[:, 3].astype(int) - base).reshape(2, 48).mean(0)
    draws = np.random.default_rng(255).integers(48, size=(20000, 48))
    stats = dict(
        passed=bool(passed),
        union_with_instruct_all=int((other | h[:, 3]).sum()),
        oracle=int(h.any(1).sum()),
        all_minus_base_ci95=np.quantile(delta[draws].mean(1), [0.025, 0.975]).tolist(),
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
