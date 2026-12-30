import time, json
from pathlib import Path
import numpy as np
from scipy.special import log_softmax, logit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def features(scores):
    assert scores.shape[1:] == (4, 3)
    pred = scores.argmax(2)
    top = np.sort(log_softmax(scores, axis=2), axis=2)
    gap = top[:, :, -1] - top[:, :, -2]
    cols = []
    for i in range(1, 4):
        onehot = np.broadcast_to(np.eye(3)[i - 1], (len(scores), 3))
        cols.append(
            np.column_stack(
                [
                    top[:, :, -1],
                    gap,
                    pred == pred[:, i, None],
                    pred == pred[:, 0, None],
                    onehot,
                ]
            )
        )
    return np.stack(cols, 1), pred, gap


def switch(pred, gain, cut):
    valid = pred[:, 1:] != pred[:, 0, None]
    g = np.where(valid, gain, -np.inf)
    return np.where(g.max(1) > cut, 1 + g.argmax(1), 0)


def events(pred, ref):
    correct = pred == ref[:, None]
    return [
        correct[:, 1:] & ~correct[:, 0, None],
        ~correct[:, 1:] & correct[:, 0, None],
    ]


def fit(x, y, c, stats):
    stats["fits"] += 1
    if np.unique(y).size < 2:
        return lambda z: np.full(len(z), (y.sum() + 1) / (len(y) + 2))
    model = LogisticRegression(C=c, max_iter=500).fit(x, y)
    it = int(model.n_iter_[0])
    assert it < 500
    stats["coefficients"] += x.shape[1] + 1
    stats["gradient_flops_proxy"] += 4 * len(y) * x.shape[1] * it
    return lambda z: model.predict_proba(z)[:, 1]


def train(scores, labels):
    assert len(labels) == 160 * 8
    x, pred, gap = features(scores)
    dis = pred[:, 1:] != pred[:, 0, None]
    a, b, c = 96 * 8, 128 * 8, 160 * 8
    stats = dict(fits=0, coefficients=0, gradient_flops_proxy=0)
    scaler = StandardScaler().fit(x[:a][dis[:a]])
    z = scaler.transform(x.reshape(-1, 19)).reshape(x.shape)
    idx = [
        (8 * np.random.default_rng(k).integers(96, size=(96, 1)) + np.arange(8)).ravel()
        for k in range(10)
    ]
    calibrated = []
    for target in events(pred[:b], labels[:b]):
        prob = []
        for ix in idx:
            mask = dis[ix]
            f = fit(z[ix][mask], target[ix][mask], 0.1, stats)
            prob.append(f(z[a:].reshape(-1, 19)).reshape(-1, 3))
        logits = logit(np.clip(np.mean(prob, axis=0), 1e-8, 1 - 1e-8))[..., None]
        valid = dis[a:b]
        cal = fit(logits[: b - a][valid], target[a:b][valid], 1, stats)
        calibrated.append(cal(logits[b - a :].reshape(-1, 1)).reshape(-1, 3))
    gain = calibrated[0] - calibrated[1]

    def metric(cut):
        d = switch(pred[b:c], gain[: c - b], cut)
        hits = pred[np.arange(b, c), d] == labels[b:c]
        return int(hits.reshape(-1, 2).all(1).sum()), cut

    stats["validation_hits"], cut = max(metric(k) for k in [0, 0.02, 0.05, 0.1, 1])
    stats["threshold"] = cut
    d = switch(pred[c:], gain[c - b :], cut)
    return np.column_stack(
        [d, gap[c:].argmax(1), *[v[c - b :] for v in calibrated]]
    ), stats


if __name__ == "__main__":
    start = time.monotonic()
    scores = np.loadtxt(
        "audit.csv", delimiter=",", skiprows=1, usecols=range(12)
    ).reshape(-1, 4, 3)
    labels = np.loadtxt(
        "audit.csv", delimiter=",", skiprows=1, max_rows=1280, usecols=12
    )
    out, stats = train(scores, labels)
    stats["seconds"] = time.monotonic() - start
    Path("training.json").write_text(json.dumps(stats, indent=2))
    np.savetxt(
        "policy.csv",
        out,
        delimiter=",",
        fmt="%.17g",
        header="choice,margin,rescue14,rescue31,rescueMean,harm14,harm31,harmMean",
        comments="",
    )
