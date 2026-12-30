import json, sys, numpy as np
from pathlib import Path


def report():
    env = json.loads(Path("test_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("../162/test.csv", delimiter=",", skiprows=1)[:, :60].reshape(
        288, 10, 6
    )
    b = np.loadtxt("test.csv", delimiter=",", skiprows=1)[:, :72].reshape(288, 12, 6)
    np.testing.assert_allclose(
        a[:, [0, 1, 2, 3, 4, 6]], b[:, [0, 1, 2, 3, 4, 10]], rtol=0, atol=1e-8
    )
    w = json.loads(Path("../156/choice.json").read_text())
    p = np.exp(-b[:, [0, 1, 2, 4, 5, 6, 7, 8], 3:])
    np.testing.assert_allclose(
        -np.log(np.einsum("nit,i->nt", p, w)), b[:, -1, 3:], rtol=0, atol=1e-8
    )
    controls = dict(isolated=a[:, 9], intact=a[:, 6], collapsed=a[:, 7], large=a[:, 2])
    draws = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(24, size=(20000, 24))
    ci = {}
    y = b[:, -1]
    rows = ["method,p1,p2,em,novel,nll"]
    missed = ~a[:, [0, 1, 2, 3, 6, 7], 2].any(1)
    for name, z in {**controls, "full": y}.items():
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        *z[:, :3].sum(0).astype(int),
                        int(z[missed, 2].sum()),
                        z[:, 3:].mean(),
                    ],
                )
            )
        )
        if name != "full":
            d = (z[:, 3:] - y[:, 3:]).reshape(24, -1).mean(1)
            ci[name] = [d.mean(), *np.quantile(d[draws].mean(1), [0.00625, 0.99375])]
    out = dict(mean_gain_lo_hi=ci, passes=all(v[1] > 1e-12 for v in ci.values()))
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
