import numpy as np


def select(g, groups):
    a = g[groups == 1].mean(0)
    b = g[groups == 2].mean(0)
    score = a - abs(b)
    selected = np.argsort(-score)[:8]
    rng = np.random.default_rng(317)
    random = []
    for layer in np.unique(selected // 9):
        k = sum(selected // 9 == layer)
        random.extend(rng.choice(9, k, replace=False) + 9 * layer)
    return dict(
        selected=selected.tolist(),
        random=list(map(int, random)),
        minimum=float(score[selected].min()),
        overlap=len(set(np.argsort(-a)[:8]) & set(np.argsort(b)[:8])),
    )
