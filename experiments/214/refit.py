import json
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression

columns = {"L": slice(0, 1), "D": slice(1, 2), "A": slice(0, 2)}


def load(split):
    x = np.loadtxt(
        "ablation.csv" if split == "test" else "../211/event_" + split + ".csv",
        delimiter=",",
    )
    assert x.shape[1] == 25 and np.isfinite(x).all()
    h = (x[:, :2] == x[:, 3:5]).all(1)[:, None] & (x[:, 2, None] == x[:, 5:7])
    return x[:, 7:], h


def counts(h, t):
    y = np.where(t, h[:, 1], h[:, 0]).reshape(-1, 4)
    a, b = int(y[:, 0].sum()), int(y[:, 1:].sum())
    return [3 * a + b, a, b]


def predict(f, m):
    z = f @ np.array(m["w"]) + m["b"]
    return 1 / (1 + np.exp(-np.clip(z, -100, 100)))


def score(f, models, k):
    p = models[k]
    return predict(f[:, columns[k]], p["rescue"]) - predict(f[:, columns[k]], p["harm"])


def fit():
    f, h = load("train")
    cal, hc = load("cal")
    models = {}
    weight = np.where(np.arange(len(h)) % 4 == 0, 1.5, 0.5)
    for k, sl in list(columns.items())[:2]:
        x = f[:, sl]
        mean = x.mean(0)
        sd = x.std(0).clip(1e-8)
        models[k] = {}
        for event, y in [("rescue", h[:, 1] & ~h[:, 0]), ("harm", h[:, 0] & ~h[:, 1])]:
            clf = LogisticRegression(C=0.1, tol=1e-9, max_iter=500).fit(
                (x - mean) / sd, y, sample_weight=weight
            )
            w = clf.coef_[0] / sd
            models[k][event] = dict(
                w=w.tolist(),
                b=clf.intercept_[0] - mean @ w,
                iterations=int(clf.n_iter_[0]),
            )
        a = score(cal, models, k)
        models[k]["threshold"] = max(
            np.arange(-30, 31) / 100,
            key=lambda t: (counts(hc, a >= t)[0], -(a >= t).sum(), t),
        )
    return models


if __name__ == "__main__":
    Path("lock.json").write_text(json.dumps(fit(), indent=2))
