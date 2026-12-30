import time, json, csv
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from evaluate import C, N, V, T, hit, interval, names


def features(pred, o):
    eq = pred[:, 2:, None, :] == pred[:, None, :, :]
    votes = eq.all(-1).sum(2)
    x = np.concatenate(
        [
            np.tile(np.eye(4), (len(pred), 1, 1)),
            eq.reshape(len(pred), 4, 12),
            votes[:, :, None],
            np.repeat(o[:, None], 4, axis=1),
        ],
        2,
    )
    return x, votes.argmax(1) + 2


def select(p, cut):
    return np.where(p.max(1) - p[:, 0] > cut, p.argmax(1) + 2, 2)


def main():
    start = time.monotonic()
    old, fresh = np.load("paths.npz"), np.load("fresh.npz")
    pred, o, y = [
        np.concatenate([old[k][: N + V], fresh[k]]) for k in ("pred", "o", "y")
    ]
    x, vote = features(pred, o)
    ok = (pred == y[:, None]).all(2)
    x = x.reshape(-1, x.shape[-1])
    z = StandardScaler().fit(x[: 4 * N]).transform(x)
    model = LogisticRegression(C=0.02, max_iter=300).fit(
        z[: 4 * N], ok[:N, 2:].flatten()
    )
    p = model.predict_proba(z[4 * N :])[:, 1].reshape(-1, 4)
    cut = max(
        C["thresholds"], key=lambda c: (hit(ok[N : N + V], select(p[:V], c)).sum(), c)
    )
    q = select(p[V:], cut)
    test = ok[-T:]
    base = test[:, 2]
    novel = ~test[:, :3].any(1)
    result = {}
    for k, a in {
        **{n: np.full(T, i) for i, n in enumerate(names)},
        "vote": vote[-T:],
        "pooled": q,
    }.items():
        b = hit(test, a)
        result[k] = dict(
            correct=int(b.sum()),
            rescue=int((b & ~base).sum()),
            harm=int((~b & base).sum()),
            exclusive=int((novel & b).sum()),
        )
    score = hit(test, q).astype(int)
    report = dict(
        results=result,
        threshold=cut,
        adopt=int((q != 2).sum()),
        eligible=int(novel.sum()),
        coefficients=model.coef_.size + 1,
        iterations=int(model.n_iter_[0]),
        paired={n: interval(score - test[:, i]) for i, n in enumerate(names[:3])},
        prefixes=int(fresh["prefixes"].sum()),
        seconds=time.monotonic() - start,
    )
    Path("fresh.json").write_text(json.dumps(report, indent=2))
    with open("fresh.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["item", *names, "vote", "pooled"])
        for i, row in enumerate(test):
            w.writerow([i, *row.astype(int), vote[-T:][i], q[i]])


if __name__ == "__main__":
    main()
