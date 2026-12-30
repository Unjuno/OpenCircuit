from pathlib import Path
import numpy as np, json, sys


def load(folder):
    env = json.loads((folder / "test_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"]
    )
    z = np.loadtxt(folder / "test.csv", delimiter=",", skiprows=1)[:, :72].reshape(
        288, 12, 6
    )
    assert np.isfinite(z).all() and (np.diff(z[:, :, :3], axis=2) <= 0).all()
    return z


def report():
    a, b = load(Path("../158")), load(Path("."))
    np.testing.assert_allclose(
        a[:, [0, 1, 2, 3, 10]], b[:, [0, 1, 2, 3, 10]], rtol=0, atol=1e-8
    )
    w = json.loads(Path("../156/choice.json").read_text())
    for x in [a, b]:
        ref = -np.log(
            np.einsum("nit,i->nt", np.exp(-x[:, [0, 1, 2, 4, 5, 6, 7, 8], 3:]), w)
        )
        np.testing.assert_allclose(ref, x[:, -1, 3:], atol=1e-8, rtol=0)
    null = -np.log(
        np.einsum("nit,i->nt", np.exp(-a[:, :3, 3:]), [w[0], w[1], sum(w[2:])])
    )
    draws = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(24, size=(20000, 24))
    ci = {}
    for name, delta in [
        ("nll_gain", (b[:, -1, 3:] - a[:, -1, 3:]).mean(1)),
        ("em", a[:, -1, 2] - b[:, -1, 2]),
    ]:
        d = delta.reshape(24, 12).mean(1)
        ci[name] = [d.mean(), *np.quantile(d[draws].mean(1), [0.0125, 0.9875])]
    out = dict(
        mean_lo_hi=ci,
        passes=all(z[1] > 1e-12 for z in ci.values()),
        collapsed_nll=null.mean(),
    )
    rows = ["method,p1,p2,em,nll"]
    for name, x in [("original", a), ("neighbor", b)]:
        rows.append(
            ",".join(
                map(str, [name, *x[:, -1, :3].sum(0).astype(int), x[:, -1, 3:].mean()])
            )
        )
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
        print(s)
