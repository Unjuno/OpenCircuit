import sys, json
from pathlib import Path

sys.path.insert(0, "../139")
from router import features, labels, route, np
from lock import load


def changed(x):
    t = x.argmax(1)
    return t[:, 3:] != t[:, 1, None]


def fit():
    paths = list(range(3, 8))
    a, b, v = map(load, ["../134/dev.csv", "../134/test.csv", "../136/dev.csv"])
    x = features(a, paths)[changed(a)]
    y = labels(a, paths)[changed(a)]
    mu = x.mean(0)
    sd = x.std(0).clip(0.01)
    z = (x - mu) / sd
    w = np.linalg.solve(z.T @ z + 10 * np.eye(9), z.T @ y)
    bias = (labels(b, paths) - (features(b, paths) - mu) / sd @ w)[changed(b)].mean(0)
    m = dict(
        paths=paths,
        mu=mu.tolist(),
        sd=sd.tolist(),
        w=w.tolist(),
        bias=bias.tolist(),
        train=len(x),
        cal=int(changed(b).sum()),
    )
    h = v[:, 0] > v[:, 1:].max(1)
    m["threshold"] = max(
        [2, 0.1, 0.05, 0, -0.05],
        key=lambda t: h[np.arange(len(v)), route(v, m, t)].sum(),
    )
    return m


if __name__ == "__main__":
    m = fit()
    with open("choice.json", "x") as f:
        json.dump(m, f, indent=2)
    print(m["threshold"], m["train"], m["cal"])
