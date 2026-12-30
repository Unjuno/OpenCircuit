import sys
from fit import Path, json, np, read, lock


def report():
    w = json.loads(Path("choice.json").read_text())
    np.testing.assert_allclose(w, lock())
    response = json.loads(Path("../166/choice.json").read_text())[0]
    rng = np.random.default_rng(json.loads(Path("config.yaml").read_text())["seed"])
    ci = {}
    rows = ["phase,method,nll,ppl"]
    for s, n in [("165", 24), ("167", 16)]:
        x, a = read(s)
        cal = -np.log(np.exp(-x) @ w)
        y = -np.log(np.exp(-a[:, :, [0, 1, 2, *range(4, 14)]]) @ response)
        if s == "167":
            np.testing.assert_allclose(y, a[:, :, 18], rtol=0, atol=1e-8)
        d = (cal - y).reshape(n, -1).mean(1)
        draws = rng.integers(n, size=(20000, n))
        ci[s] = [d.mean(), *np.quantile(d[draws].mean(1), [0.0125, 0.9875])]
        for name, v in [("intact", a[:, :, 14]), ("calibrated", cal), ("joint", y)]:
            rows.append(f"{s},{name},{v.mean()},{np.exp(v.mean())}")
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(
            dict(mean_gain_lo_hi=ci, passes=all(v[1] > 1e-12 for v in ci.values())),
            indent=2,
        )
        + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
        print(s)
