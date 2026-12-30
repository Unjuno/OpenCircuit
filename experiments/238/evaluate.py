from addition import np, Path, json
import sys


def report():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"][1]
    )
    x = np.loadtxt("screen.csv", delimiter=",", dtype=int)
    assert x.shape == (160, 10)
    hit = (
        (x[:, 0, None] == x[:, 3, None])
        & (x[:, 4:].reshape(160, 3, 2) == x[:, None, 1:3]).all(2)
    ).reshape(10, 16, 3)
    rows = ["seed,intact,joint,one,rescue,harm,plain_delta,carry_delta"]
    for i, h in enumerate(hit):
        a, b, c = h.T
        d = b.astype(int) - a
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        23801 + i,
                        a.sum(),
                        b.sum(),
                        c.sum(),
                        (b & ~a).sum(),
                        (~b & a).sum(),
                        d[:8].sum(),
                        d[8:].sum(),
                    ],
                )
            )
        )
    rates = hit.mean(1)
    diff = rates[:, 1, None] - rates[:, [0, 2]]
    idx = np.random.default_rng(23811).integers(10, size=(20000, 10))
    ci = np.quantile(diff[idx].mean(1), [0.0125, 0.9875], axis=0)
    out = dict(
        passed=bool((ci[0] > 0).all() and (diff[:, 0] > 0).sum() >= 7),
        hits=hit.sum((0, 1)).tolist(),
    )
    for j, k in enumerate(["intact", "one"]):
        d = diff[:, j]
        out[k] = dict(
            mean=d.mean(),
            median=np.median(d),
            sd=d.std(ddof=1),
            minimum=d.min(),
            maximum=d.max(),
            success=(d > 0).mean(),
            ci=ci[:, j].tolist(),
        )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
