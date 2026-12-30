from pathlib import Path
import numpy as np, json, math, time


def values(p, w):
    n = len(w) - 3
    baseline = p[:, :3] @ np.r_[w[:2], sum(w[2:])]
    increments = (p[:, 3:] - p[:, 2, None]) * w[3:]
    masks = np.array([[bool(i & (1 << j)) for j in range(n)] for i in range(1 << n)])
    logs = np.log(baseline[:, None] + increments @ masks.T)
    result = np.zeros_like(increments)
    for j in range(n):
        for i in np.flatnonzero(~masks[:, j]):
            result[:, j] += (logs[:, i + (1 << j)] - logs[:, i]) / (
                n * math.comb(n - 1, int(masks[i].sum()))
            )
    np.testing.assert_allclose(result.sum(1), logs[:, -1] - logs[:, 0], atol=1e-10)
    return result


def load(phase):
    x = np.loadtxt(f"../{phase}/test.csv", delimiter=",", skiprows=1)[:, :72].reshape(
        288, 12, 6
    )
    p = np.exp(-x[:, [0, 1, 2, 4, 5, 6, 7, 8], 3:].transpose(0, 2, 1).reshape(-1, 8))
    w = np.array(json.loads(Path("../156/choice.json").read_text()))
    np.testing.assert_allclose(
        -np.log(p @ w), x[:, 11, 3:].flatten(), atol=1e-8, rtol=0
    )
    return values(p, w).reshape(24, 36, 5).mean(1)


def report():
    a, b = load(158), load(159)
    draws = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(24, size=(20000, 24))
    rows = ["head,mean,lo,hi,neighbor_mean,diff,diff_lo,diff_hi"]
    passing = []
    for i, h in enumerate(json.loads(Path("../158/config.yaml").read_text())["bank"]):
        d = a[:, i] - b[:, i]

        def interval(v):
            return [v.mean(), *np.quantile(v[draws].mean(1), [0.0025, 0.9975])]

        u, v = interval(a[:, i]), interval(d)
        if min(u[1], v[1]) > 1e-12:
            passing.append(h)
        rows.append(",".join(map(str, [h, *u, b[:, i].mean(), *v])))
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(
            dict(total_gain=a.mean(0).sum(), nominations=passing), indent=2
        ),
    }


if __name__ == "__main__":
    start = time.perf_counter()
    for f, s in report().items():
        Path(f).write_text(s)
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.perf_counter() - start,
                model_calls=0,
                updates=0,
                numpy=np.__version__,
            )
        )
    )
