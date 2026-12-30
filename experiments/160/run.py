from pathlib import Path
import json, time, numpy as np


def signed_sums(x):
    a = np.zeros(1)
    for v in x:
        a = np.r_[a + v, a - v]
    return a


def pvalue(d):
    left, right = np.array_split(d, 2)
    a = signed_sums(left)
    b = np.sort(signed_sums(right))
    t = abs(d.sum()) - 1e-12
    if t <= 0:
        return 1.0
    return float(
        (
            np.searchsorted(b, -t - a, side="right")
            + len(b)
            - np.searchsorted(b, t - a)
        ).sum()
        / (len(a) * len(b))
    )


def report():
    cfg = json.loads(Path("config.yaml").read_text())
    a = np.loadtxt("../158/test.csv", delimiter=",", skiprows=1)[:, :72].reshape(
        cfg["books"], 12, 12, 6
    )
    delta = a[:, :, 10, 3:] - a[:, :, 11, 3:]
    d = delta.mean((1, 2))
    loo = (d.sum() - d) / (len(d) - 1)
    p = pvalue(d)
    out = dict(
        mean=d.mean(),
        median=np.median(d),
        std=d.std(ddof=1),
        minimum=d.min(),
        maximum=d.max(),
        positive=int((d > 0).sum()),
        by_token=delta.mean((0, 1)).tolist(),
        loo_range=[loo.min(), loo.max()],
        p=p,
        fragile=bool(loo.min() <= 0 or p > cfg["alpha"]),
    )
    books = json.loads(Path("../158/config.yaml").read_text())["test"]
    rows = ["book,nll_gain,omitted_mean"] + [
        f"{b},{v},{l}" for b, v, l in zip(books, d, loo)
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
                updates=0,
                numpy=np.__version__,
            )
        )
    )
