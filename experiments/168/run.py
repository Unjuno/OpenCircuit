import json, numpy as np, time
from pathlib import Path


def restore(p, w):
    null = p[:, :3] @ np.r_[w[:2], sum(w[2:])]
    a = (p[:, 3:8] - p[:, 2, None]) @ w[3:8]
    b = (p[:, 8:] - p[:, 2, None]) @ w[8:]
    return -np.log(np.column_stack([null, null + a, null + b, null + a + b]))


def report():
    w = np.array(json.loads(Path("../166/choice.json").read_text())[0])
    rng = np.random.default_rng(json.loads(Path("config.yaml").read_text())["seed"])
    rows = ["phase,null,only14,only31,joint,interaction_gain,half_minus_joint"]
    ci = {}
    for phase, n, k in [(165, 24, 17), (167, 16, 19)]:
        a = np.loadtxt(f"../{phase}/test.csv", delimiter=",", skiprows=1)[
            :, : k * 6
        ].reshape(n * 12, k, 6)[:, :, 3:]
        p = np.exp(-a[:, [0, 1, 2, *range(4, 14)]].transpose(0, 2, 1).reshape(-1, 13))
        loss = restore(p, w)
        np.testing.assert_allclose(loss[:, 3], -np.log(p @ w), rtol=0, atol=1e-9)
        if phase == 167:
            np.testing.assert_allclose(
                loss[:, 3], a[:, 18].flatten(), rtol=0, atol=1e-8
            )
        half = -np.log(np.exp(-a[:, 15:17]).mean(1)).mean()
        z, u, v, y = loss.mean(0)
        rows.append(",".join(map(str, [phase, z, u, v, y, u + v - z - y, half - y])))
        draws = rng.integers(n, size=(20000, n))
        for j, name in enumerate(["null", "only14", "only31"]):
            d = (loss[:, j] - loss[:, 3]).reshape(n, -1).mean(1)
            ci[f"{phase}_{name}"] = [
                d.mean(),
                *np.quantile(d[draws].mean(1), [0.025 / 6, 1 - 0.025 / 6]),
            ]
    out = dict(mean_gain_lo_hi=ci, passes=all(v[1] > 1e-12 for v in ci.values()))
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
                updates=0,
                model_calls=0,
            )
        )
    )
