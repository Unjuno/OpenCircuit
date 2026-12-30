from fit import json, Path, read, lock, np
import sys


def report():
    w = json.loads(Path("choice.json").read_text())
    np.testing.assert_allclose(w, lock())
    x, b = read("test")
    head = -np.log(np.exp(-x) @ w)
    gain = {}
    rows = ["context,method,nll,ppl"]
    for i, n in enumerate([7, 32]):
        for name, j in [
            ("intact", 10),
            ("mlp", 11),
            ("70M", 2),
            ("mix", 3),
            ("heads", None),
        ]:
            v = b[:, i, j, :] if j is not None else head[:, i]
            rows.append(f"{n},{name},{v.mean()},{np.exp(v.mean())}")
            if j is not None and (i or j >= 10):
                gain[f"{n}_{name}"] = (v - head[:, i]).reshape(16, -1).mean(1)
    assert len(gain) == 6
    draws = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(16, size=(20000, 16))
    ci = {
        k: [d.mean(), *np.quantile(d[draws].mean(1), [0.025 / 6, 1 - 0.025 / 6])]
        for k, d in gain.items()
    }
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
