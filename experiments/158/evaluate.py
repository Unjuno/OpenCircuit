from pathlib import Path
import json, sys, numpy as np

names = [
    "14M",
    "31M",
    "70M",
    "mix",
    "head1",
    "head6",
    "head13",
    "head18",
    "head23",
    "gate",
    "intact",
    "expanded",
]


def assess(z):
    p = z[:, :, :3]
    nll = z[:, :, 3:]
    assert np.isin(p, [0, 1]).all() and (np.diff(p, axis=2) <= 0).all()
    assert (nll >= 0).all() and np.isfinite(nll).all()
    for i, ids, w in [
        (10, [0, 1, 2], json.loads(Path("../154/choice.json").read_text())[0]),
        (
            11,
            [0, 1, 2, 4, 5, 6, 7, 8],
            json.loads(Path("../156/choice.json").read_text()),
        ),
    ]:
        v = -np.log(np.einsum("nit,i->nt", np.exp(-nll[:, ids]), w))
        np.testing.assert_allclose(v, nll[:, i], atol=1e-8, rtol=0)
    draws = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(24, size=(20000, 24))
    h = p[:, :, 2]
    miss = ~h[:, [0, 1, 2, 3, 10]].any(1)
    report = {}
    for label, y in [("nll_gain", -nll.mean(2)), ("em", h)]:
        ci = {}
        for i in [0, 1, 2, 3, 10]:
            d = (y[:, -1] - y[:, i]).reshape(24, 12).mean(1)
            ci[names[i]] = [d.mean(), *np.quantile(d[draws].mean(1), [0.005, 0.995])]
        report[label] = dict(
            mean_lo_hi=ci,
            passes=bool(
                all(v[1] > 1e-12 for v in ci.values())
                and (label != "em" or h[miss, -1].any())
            ),
        )
    rows = ["method,p1,p2,em,novel,rescue,harm,nll,ppl"]
    for i, name in enumerate(names):
        d = h[:, i] - h[:, 10]
        m = nll[:, i].mean()
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        *p[:, i].sum(0).astype(int),
                        int(h[miss, i].sum()),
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
        "summary.json": json.dumps(report, indent=2) + "\n",
    }


if __name__ == "__main__":
    env = json.loads(Path("test_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"]
    )
    x = np.loadtxt("test.csv", delimiter=",", skiprows=1)
    assert x.shape == (288, 74)
    for f, s in assess(x[:, :72].reshape(288, 12, 6)).items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
        print(s)
