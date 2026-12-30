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


