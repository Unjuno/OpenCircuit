import json
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression

columns = {"A": slice(0, 2), "B": slice(None), "C": slice(2, None)}


def load(split):
    x = np.loadtxt("event_" + split + ".csv", delimiter=",")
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


def policies(f, models):
    return dict(
        never=np.zeros(len(f), bool),
        local=f[:, 0] >= 0.85,
        donor=f[:, 1] >= 0.95,
        **{k: score(f, models, k) >= models[k]["threshold"] for k in ["A", "C", "B"]},
    )


def fit():
    f, h = load("train")
    cal, hc = load("cal")
    val, hv = load("val")
    models = {}
    weight = np.where(np.arange(len(h)) % 4 == 0, 1.5, 0.5)
    for k, sl in columns.items():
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
    scores = {k: counts(hv, t) for k, t in policies(val, models).items()}
    best = max(scores, key=scores.get)
    advance = (
        best in columns
        and scores[best][0] > max(scores[k][0] for k in ["local", "donor"])
        and scores[best][1] >= scores["never"][1] - 8
    )
    return dict(models=models, selected=best, advance=advance)


if __name__ == "__main__":
    Path("lock.json").write_text(json.dumps(fit(), indent=2))
