from fit import lock, json, np, Path
import sys


def report():
    env = json.loads(Path("test_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"]
    )
    c = json.loads(Path("config.yaml").read_text())
    assert not set(c["test"]) & set(
        json.loads(Path("../150/config.yaml").read_text())["test"]
    )
    weights = json.loads(Path("choice.json").read_text())
    np.testing.assert_allclose(weights[0], lock()[0])
    np.testing.assert_allclose(weights[1], lock()[1])
    a = (
        np.loadtxt("test.csv", delimiter=",", skiprows=1)
        .reshape(192, 10, 3)
        .transpose(0, 2, 1)
    )
    assert np.isfinite(a).all() and (a >= 0).all()

    def blend(ids, w):
        return -np.log(np.exp(-a[:, :, ids]) @ w)

    np.testing.assert_allclose(blend([0, 1, 2], np.ones(3) / 3), a[:, :, 3], atol=1e-8)
    refs = {n: a[:, :, j] for j, n in enumerate(["14M", "31M", "70M", "mix"])}
    refs["intact"] = blend([0, 1, 2], weights[0])
    y = blend([0, 1, 2, 4, 5, 6, 7, 8], weights[1])
    draws = np.random.default_rng(c["seed"]).integers(16, size=(20000, 16))
    ci = {}
    for name, v in refs.items():
        d = (v - y).reshape(16, -1).mean(1)
        ci[name] = [d.mean(), *np.quantile(d[draws].mean(1), [0.005, 0.995])]
    rows = ["method,nll,ppl"]
    for name, v in {**refs, "expanded": y, "gate": a[:, :, 9]}.items():
        rows.append(f"{name},{v.mean()},{np.exp(v.mean())}")
    out = dict(mean_gain_lo_hi=ci, passes=all(z[1] > 1e-12 for z in ci.values()))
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
