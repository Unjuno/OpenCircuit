import numpy as np

groups = {
    "intact": [0, 1],
    "positive": [0, 1, 2, 3, 4, 5, 6],
    "negative": [0, 1, 7, 8, 9, 10, 11],
}


def fit(p):
    w = np.ones(p.shape[1]) / p.shape[1]
    for _ in range(200):
        q = p * w
        w = (q / q.sum(1, keepdims=True)).mean(0)
    return w
