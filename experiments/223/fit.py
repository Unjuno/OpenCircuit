from pathlib import Path
import json, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from scipy.special import expit

WIDTH = {"combined": 19, "host": 18, "confidence": 2}


def features(x, donor):
    return np.column_stack([x[:, 14:], donor[:, 1]])


def read():
    x = np.loadtxt("branches.csv", delimiter=",")
    d = np.loadtxt("donor.csv", delimiter=",")
    assert x.shape == (960, 32) and d.shape == (960, 2)
    assert np.isfinite(x).all() and np.isfinite(d).all()
    np.testing.assert_array_equal(d[:, 0], np.arange(len(x)) % 4 != 0)
    prefix = (x[:, :4] == x[:, 6:10]).all(1)
    a = prefix & (x[:, 4:6] == x[:, 10:12]).all(1)
    b = prefix & (x[:, 4:6] == x[:, 12:14]).all(1)
    return features(x, d), a, b, d[:, 0].astype(bool)


def predict(x, m):
    return expit(x[:, : len(m["w"])] @ m["w"] + m["bias"])


def score(x, m):
    return predict(x, m["rescue"]) - predict(x, m["harm"])


def utility(y):
    return int(2 * y[::4].sum() + y.sum())


def calibrate(s, a, b):
    def rank(t):
        take = s >= t
        return utility(np.where(take, b, a)), -int(take.sum()), t

    return max([i / 100 for i in range(-30, 31)] + [2.0], key=rank)


def train(x, a, b):
    assert len(x) == 704
    out = {}
    weight = np.where(np.arange(512) % 4 == 0, 1.5, 0.5)
    for name, width in WIDTH.items():
        z = x[:512, :width]
        mu = z.mean(0)
        sd = z.std(0).clip(1e-8)
        m = {}
        for k, y in [("rescue", b & ~a), ("harm", a & ~b)]:
            clf = LogisticRegression(C=0.1, tol=1e-9, max_iter=500).fit(
                (z - mu) / sd, y[:512], sample_weight=weight
            )
            w = clf.coef_[0] / sd
            m[k] = dict(
                w=w.tolist(),
                bias=float(clf.intercept_[0] - mu @ w),
                iterations=int(clf.n_iter_[0]),
            )
        m["threshold"] = calibrate(score(x[512:], m), a[512:], b[512:])
        out[name] = m
    return out


if __name__ == "__main__":
    x, a, b, _ = read()
    start = time.monotonic()
    models = train(x[:704], a[:704], b[:704])
    Path("lock.json").write_text(
        json.dumps(dict(models=models, seconds=time.monotonic() - start), indent=2)
    )
