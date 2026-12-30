import numpy as np, json, sys
from pathlib import Path
from sklearn.metrics import roc_auc_score


def hit(x):
    return (x[:, :2] == x[:, 3:5]).all(1)[:, None] & (x[:, 2, None] == x[:, 5:7])


def task(h, t):
    y = np.where(t, h[:, 1], h[:, 0]).reshape(-1, 4)
    return (y[:, 0] + y[:, 1:].mean(1)) / 2


def report():
    scores = np.loadtxt("scores.csv", delimiter=",")
    assert scores.shape == (1600, 11)
    c = np.loadtxt("../199/cal_compact.csv", delimiter=",")
    z = np.loadtxt("../207/slice.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(scores[320:, 0], z[:, 8], atol=1e-6, rtol=0)
    rows = ["seed,threshold,balanced,auc,lookup,cross"]
    values = []
    for j, p in enumerate(scores.T):
        a, b = p[:320], p[320:]
        threshold = max(
            np.arange(1, 20) / 20,
            key=lambda t: (round(task(hit(c), a >= t).mean(), 10), -(a >= t).sum(), t),
        )
        take = b >= threshold
        if j == 0:
            np.testing.assert_array_equal(take, z[:, 8] >= 0.95)
        h = hit(z)
        y = np.where(take, h[:, 1], h[:, 0]).reshape(-1, 4)
        values.append(task(h, take))
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        j - 1,
                        threshold,
                        values[-1].mean(),
                        roc_auc_score(np.arange(len(b)) % 4 != 0, b),
                        y[:, 0].sum(),
                        y[:, 1:].sum(),
                    ],
                )
            )
        )
    controls = np.stack(values[1:])
    m = controls.mean(1)
    d = values[0] - controls.mean(0)
    draws = np.random.default_rng(20801).integers(320, size=(20000, 320))
    ci = np.quantile(d[draws].mean(1), [0.025, 0.975])
    out = dict(
        mean=m.mean(),
        median=np.median(m),
        sd=m.std(ddof=1),
        minimum=m.min(),
        maximum=m.max(),
        beaten=int((m < values[0].mean()).sum()),
        gain=d.mean(),
        ci=ci.tolist(),
        passes=bool(ci[0] > 0 and values[0].mean() > m.max()),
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
