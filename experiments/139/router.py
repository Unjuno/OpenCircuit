import numpy as np


def features(x, paths):
    top = x.argmax(1)
    gap = np.diff(np.sort(x, axis=1)[:, -2:], axis=1)[:, 0]
    values = []
    for j in paths:
        i = np.arange(len(x))
        a, b = top[:, 1], top[:, j]
        values.append(
            np.column_stack(
                [
                    gap[:, :3],
                    gap[:, j],
                    a == b,
                    b == top[:, 0],
                    b == top[:, 2],
                    x[i, a, 1] - x[i, b, 1],
                    x[i, b, j] - x[i, a, j],
                ]
            )
        )
    return np.stack(values, 1)


def labels(x, paths):
    h = x[:, 0] > x[:, 1:].max(1)
    return np.stack([h[:, paths] & ~h[:, 1, None], ~h[:, paths] & h[:, 1, None]], 2)


def fit(train, cal, paths):
    a = features(train, paths).reshape(-1, 9)
    y = labels(train, paths).reshape(-1, 2)
    mu = a.mean(0)
    sd = a.std(0).clip(0.01)
    z = (a - mu) / sd
    w = np.linalg.solve(z.T @ z + 10 * np.eye(9), z.T @ y)
    bias = (labels(cal, paths) - (features(cal, paths) - mu) / sd @ w).mean((0, 1))
    return dict(
        paths=paths, mu=mu.tolist(), sd=sd.tolist(), w=w.tolist(), bias=bias.tolist()
    )


def route(x, m, threshold):
    paths = m["paths"]
    f = features(x, paths)
    p = (((f - m["mu"]) / m["sd"]) @ m["w"] + m["bias"]).clip(0, 1)
    score = p[:, :, 0] - p[:, :, 1]
    score[x.argmax(1)[:, paths] == x.argmax(1)[:, 1, None]] = -2
    return np.where(score.max(1) > threshold, np.array(paths)[score.argmax(1)], 1)


def select(train, cal, val, paths):
    m = fit(train, cal, paths)
    hits = val[:, 0] > val[:, 1:].max(1)
    m["threshold"] = max(
        [2, 0.1, 0.05, 0, -0.05],
        key=lambda t: hits[np.arange(len(val)), route(val, m, t)].sum(),
    )
    return m
