from fit import lock, np, Path, json
import time
from contextlib import chdir
import runpy


def report():
    weights = json.loads(Path("choice.json").read_text())
    np.testing.assert_allclose(weights, lock())
    with chdir("../165"):
        _, nll, _ = runpy.run_path("evaluate.py")["load"]()
    p = np.exp(-nll[:, [0, 1, 2, *range(4, 14)]]).transpose(0, 2, 1)
    joint = -np.log(p @ weights[0])
    null = -np.log(p[:, :, [0, 1] + [2] * 11] @ weights[1])
    refs = {
        n: nll[:, j]
        for j, n in zip(
            [0, 1, 2, 3, 14, 15, 16],
            ["14M", "31M", "70M", "mix", "intact", "blend14", "blend31"],
        )
    }
    draws = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(24, size=(20000, 24))
    ci = {}
    for name, v in refs.items():
        d = (v - joint).reshape(24, -1).mean(1)
        ci[name] = [
            d.mean(),
            *np.quantile(d[draws].mean(1), [0.025 / 7, 1 - 0.025 / 7]),
        ]
    out = dict(mean_gain_lo_hi=ci, passes=all(v[1] > 1e-12 for v in ci.values()))
    rows = ["method,nll,ppl"] + [
        f"{k},{v.mean()},{np.exp(v.mean())}"
        for k, v in {**refs, "joint": joint, "duplicates": null}.items()
    ]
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
                model_calls=0,
                numpy=np.__version__,
                em_steps_per_fit=200,
            )
        )
    )
