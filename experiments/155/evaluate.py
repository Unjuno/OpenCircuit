import json, sys, numpy as np
from pathlib import Path

methods = (
    ["14M", "31M", "70M", "mix"]
    + [f"layer{i}" for i in range(5)]
    + ["gate", "intact", "expanded"]
)


def paired(loss):
    ref = {methods[i]: loss[:, 1, i] - loss[:, 1, -1] for i in [0, 1, 2, 3, 10]}
    ref["interaction"] = ref["intact"] - (loss[:, 0, 10] - loss[:, 0, -1])
    return ref


def load():
    env = json.loads(Path("test_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("test.csv", delimiter=",", skiprows=1).reshape(192, 2, 74)
    assert np.isfinite(a).all()
    z = a[:, :, :72].reshape(192, 2, 12, 6)
    p = z[:, :, :, :3]
    nll = z[:, :, :, 3:]
    assert (
        np.isin(p, [0, 1]).all()
        and (np.diff(p, axis=3) <= 0).all()
        and (nll >= 0).all()
    )
    w = json.loads(Path("../154/choice.json").read_text())
    for i, ids in enumerate([[0, 1, 2], [0, 1, 2, 4, 5, 6, 7, 8]]):
        avg = np.einsum("nkit,i->nkt", np.exp(-nll[:, :, ids, :]), w[i])
        np.testing.assert_allclose(
            -np.log(avg), nll[:, :, 10 + i, :], atol=1e-8, rtol=0
        )
    return p, nll, a[:, :, 72:]


def report():
    p, nll, extra = load()
    loss = nll.mean(3)
    draws = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(16, size=(20000, 16))
    ci = {}
    for label, d in paired(loss).items():
        b = d.reshape(16, 12).mean(1)
        ci[label] = [
            b.mean(),
            *np.quantile(b[draws].mean(1), [0.025 / 6, 1 - 0.025 / 6]),
        ]
    rows = ["length,method,p1,p2,em,novel,rescue_vs_intact,harm_vs_intact,nll,ppl"]
    for k, n in enumerate([7, 32]):
        h = p[:, k, :, 2]
        miss = ~h[:, [0, 1, 2, 3, 10]].any(1)
        for j, name in enumerate(methods):
            d = h[:, j] - h[:, 10]
            m = loss[:, k, j].mean()
            rows.append(
                ",".join(
                    map(
                        str,
                        [
                            n,
                            name,
                            *p[:, k, j].sum(0).astype(int),
                            int(h[miss, j].sum()),
                            (d > 0).sum(),
                            (d < 0).sum(),
                            m,
                            np.exp(m),
                        ],
                    )
                )
            )
    ok = all(v[1] > 1e-12 for v in ci.values())
    out = dict(
        mean_gain_lo_hi=ci,
        nll_pass=ok,
        ability_pass=bool(ok and h[miss, -1].any()),
        switch_repeat=extra.sum(0).astype(int).tolist(),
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
