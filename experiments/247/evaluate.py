from run import np, Path, json, run
import sys


def report():
    z = np.loadtxt("choices.csv", delimiter=",", dtype=int)
    np.testing.assert_array_equal(z, run())
    x = np.vstack(
        [
            np.loadtxt("../245/" + k + ".csv", delimiter=",", dtype=int)
            for k in ["sort", "reverse"]
        ]
    ).reshape(96, 4, 9)
    h = (x[:, 1:] == x[:, :1]).all(2)
    assert not (h & ~z[:, 3:].astype(bool)).any()
    a = h[:, 2]
    rows = ["arm,hits,sort,reverse,rescue,harm,valid_wrong"]
    for i, k in enumerate(["combined", "majority", "inventory"]):
        ix = (np.arange(len(x)), z[:, i])
        b = h[ix]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        k,
                        b.sum(),
                        b[:48].sum(),
                        b[48:].sum(),
                        (b & ~a).sum(),
                        (a & ~b).sum(),
                        (z[:, 3:][ix] & ~b).sum(),
                    ],
                )
            )
        )
    b = h[np.arange(len(x)), z[:, 0]]
    d = (b.astype(int) - a).reshape(2, 48).mean(0)
    out = dict(
        advance=bool(b.sum() >= a.sum() + 3 and b.sum() > max(h[:, :2].sum(0))),
        oracle=int(h.any(1).sum()),
        ci=np.quantile(
            d[np.random.default_rng(24701).integers(48, size=(20000, 48))].mean(1),
            [0.025, 0.975],
        ).tolist(),
    )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
