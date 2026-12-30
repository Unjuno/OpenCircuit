from contextlib import chdir
from pathlib import Path
import json, numpy as np, time, runpy


def collapse(w):
    return np.array([w[0], w[1], sum(w[2:])])


def report():
    train = (
        np.loadtxt("../150/test.csv", delimiter=",", skiprows=1)[:, :60]
        .reshape(192, 10, 6)[:, :, 3:]
        .transpose(0, 2, 1)
    )
    null = runpy.run_path("../154/fit.py")["fit"](train[:, :, [0, 1, 2, 2, 2, 2, 2, 2]])
    with chdir("../156"):
        x, b = runpy.run_path("fit.py")["read"]("test")
    wm = json.loads(Path("../154/choice.json").read_text())[1]
    wh = json.loads(Path("../156/choice.json").read_text())

    def reduced(w):
        return -np.log(np.exp(-x[:, :, :, :3]) @ collapse(w))

    actual = {"mlp": b[:, :, 11, :], "head": -np.log(np.exp(-x) @ wh)}
    draws = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(16, size=(20000, 16))
    rows = ["method,response_mass,short_nll,long_nll,short_collapsed,long_collapsed"]
    ci = {}
    for name, w in [("mlp", wm), ("head", wh)]:
        y = actual[name]
        rows.append(
            ",".join(
                map(str, [name, sum(w[3:]), *y.mean((0, 2)), *reduced(w).mean((0, 2))])
            )
        )
        for label, ref in [("fixed", w), ("refit", null)]:
            d = (reduced(ref)[:, 1] - y[:, 1]).reshape(16, -1).mean(1)
            ci[name + "_" + label] = [
                d.mean(),
                *np.quantile(d[draws].mean(1), [0.00625, 0.99375]),
            ]
    out = dict(
        duplicate_weights=null,
        mean_gain_lo_hi=ci,
        passes=all(a[1] > 1e-12 for a in ci.values()),
    )
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    start = time.perf_counter()
    for f, s in report().items():
        Path(f).write_text(s)
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.perf_counter() - start,
                numpy=np.__version__,
                model_calls=0,
                em_steps=200,
            )
        )
    )
