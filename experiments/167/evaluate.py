from pathlib import Path
import json, sys, numpy as np

names = (
    ["14M", "31M", "70M", "mix"]
    + [
        f"{s}_head{h}"
        for s, hs in [("14M", [1, 6, 13, 18, 23]), ("31M", [2, 12, 26, 36, 46])]
        for h in hs
    ]
    + ["intact", "blend14", "blend31", "half", "joint"]
)


def weights():
    a, b, c = [
        json.loads(Path(f"../{i}/choice.json").read_text()) for i in (154, 156, 164)
    ]
    return [a[0], b, c]


def load():
    env = json.loads(Path("test_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("test.csv", delimiter=",", skiprows=1)
    assert a.shape == (192, 116) and np.isfinite(a).all()
    z = a[:, :114].reshape(192, 19, 6)
    p = z[:, :, :3]
    nll = z[:, :, 3:]
    assert (
        np.isin(p, [0, 1]).all()
        and (np.diff(p, axis=2) <= 0).all()
        and (nll >= 0).all()
    )
    for j, (w, ids) in enumerate(
        zip(weights(), [[0, 1, 2], [0, 1, 2, *range(4, 9)], [0, 1, 2, *range(9, 14)]]),
        14,
    ):
        ref = -np.log(np.einsum("nit,i->nt", np.exp(-nll[:, ids]), w))
        np.testing.assert_allclose(nll[:, j], ref, atol=1e-8, rtol=0)
    w = json.loads(Path("../166/choice.json").read_text())[0]
    ref = -np.log(np.einsum("nit,i->nt", np.exp(-nll[:, [0, 1, 2, *range(4, 14)]]), w))
    np.testing.assert_allclose(nll[:, 18], ref, atol=1e-8, rtol=0)
    np.testing.assert_allclose(
        nll[:, 17], -np.log(np.exp(-nll[:, 15:17]).mean(1)), atol=1e-8, rtol=0
    )
    return p, nll, a[:, 114:]


def report():
    p, nll, extra = load()
    h = p[:, :, 2]
    miss = ~h[:, [0, 1, 2, 3, 14, 15, 16, 17]].any(1)
    draws = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(16, size=(20000, 16))
    out = {}
    for label, y in [("nll_gain", -nll.mean(2)), ("em", h)]:
        ci = {}
        for j in [0, 1, 2, 3, 14, 15, 16, 17]:
            d = (y[:, -1] - y[:, j]).reshape(16, 12).mean(1)
            ci[names[j]] = [
                d.mean(),
                *np.quantile(d[draws].mean(1), [0.025 / 8, 1 - 0.025 / 8]),
            ]
        out[label] = dict(
            mean_lo_hi=ci,
            passes=bool(
                all(v[1] > 1e-12 for v in ci.values())
                and (label != "em" or h[miss, -1].any())
            ),
        )
    out["changes_repeats"] = extra.sum(0).astype(int).tolist()
    rows = ["method,p1,p2,em,novel,rescue_vs_intact,harm_vs_intact,nll,ppl"]
    for i, name in enumerate(names):
        d = h[:, i] - h[:, 14]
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
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
        print(s)
