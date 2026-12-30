import numpy as np, json, sys
from pathlib import Path

names = [
    "14M",
    "31M",
    "70M",
    "mix",
    "raw1",
    "raw2",
    "intact",
    "collapsed",
    "neighbor",
    "isolated",
]


def verify(nll):
    w = json.loads(Path("../156/choice.json").read_text())
    donor = json.loads(Path("../154/choice.json").read_text())[0]
    p = np.exp(-nll)
    null = np.einsum("nit,i->nt", p[:, :3], [*w[:2], sum(w[2:])])
    intact = np.einsum("nit,i->nt", p[:, :3], donor)
    for j, v in enumerate(
        [
            intact,
            null,
            null + w[3] * (p[:, 5] - p[:, 2]),
            null + w[3] * (p[:, 4] - p[:, 2]),
        ],
        6,
    ):
        np.testing.assert_allclose(-np.log(v), nll[:, j], rtol=0, atol=1e-7)


def report():
    env = json.loads(Path("test_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("test.csv", delimiter=",", skiprows=1)
    assert a.shape == (288, 62) and np.isfinite(a).all()
    z = a[:, :60].reshape(288, 10, 6)
    p = z[:, :, :3]
    assert np.isin(p, [0, 1]).all() and (np.diff(p, axis=2) <= 0).all()
    verify(z[:, :, 3:])
    loss = z[:, :, 3:].mean(2)
    h = p[:, :, 2]
    missed = ~h[:, [0, 1, 2, 3, 6, 7]].any(1)
    draws = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(24, size=(20000, 24))
    ci = {}
    for j in [8, 7, 6, 2, 3]:
        d = (loss[:, j] - loss[:, -1]).reshape(24, 12).mean(1)
        ci[names[j]] = [d.mean(), *np.quantile(d[draws].mean(1), [0.005, 0.995])]
    out = dict(
        mean_gain_lo_hi=ci,
        passes=all(v[1] > 1e-12 for v in ci.values()),
        changed=int(a[:, -2].sum()),
    )
    rows = ["method,p1,p2,em,novel,rescued_vs_collapsed,harmed_vs_collapsed,nll,ppl"]
    for j, name in enumerate(names):
        d = h[:, j] - h[:, 7]
        m = loss[:, j].mean()
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        *p[:, j].sum(0).astype(int),
                        int(h[missed, j].sum()),
                        (d > 0).sum(),
                        (d < 0).sum(),
                        m,
                        np.exp(m),
                    ],
                )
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
