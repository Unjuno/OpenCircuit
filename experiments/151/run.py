from pathlib import Path
import json, time, numpy as np


def report():
    z = np.loadtxt("../150/test.csv", delimiter=",", skiprows=1)[:, :60].reshape(
        192, 10, 6
    )
    p = z[:, :, :3]
    nll = z[:, :, 3:].mean(2)
    rows = ["prefix,control_union,whole_union,gate_novel"]
    for i in range(3):
        h = p[:, :, i]
        miss = ~h[:, :4].any(1)
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        i + 1,
                        (~miss).sum(),
                        h[:, :9].any(1).sum(),
                        int(h[miss, -1].sum()),
                    ],
                )
            )
        )
    draws = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(16, size=(20000, 16))
    out = {}
    for label, y in [("first", p[:, :, 0]), ("nll_gain", -nll)]:
        ci = {}
        for name, j in zip(["14M", "31M", "70M", "mix", "layer2"], [0, 1, 2, 3, 6]):
            d = (y[:, -1] - y[:, j]).reshape(16, 12).mean(1)
            ci[name] = [d.mean(), *np.quantile(d[draws].mean(1), [0.0025, 0.9975])]
        out[label] = dict(mean_lo_hi=ci, passes=all(a[1] > 1e-12 for a in ci.values()))
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    t = time.perf_counter()
    for f, s in report().items():
        Path(f).write_text(s)
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.perf_counter() - t,
                numpy=np.__version__,
                model_calls=0,
                updates=0,
            )
        )
    )
