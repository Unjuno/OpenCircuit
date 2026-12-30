from pathlib import Path
import json, numpy as np


def fit(loss):
    p = np.exp(-loss.reshape(-1, loss.shape[-1]))
    w = np.ones(p.shape[1]) / p.shape[1]
    for _ in range(200):
        a = p * w
        w = (a / a.sum(1, keepdims=True)).mean(0)
    return w.tolist()


def lock():
    a = (
        np.loadtxt("../150/test.csv", delimiter=",", skiprows=1)[:, :60]
        .reshape(192, 10, 6)[:, :, 3:]
        .transpose(0, 2, 1)
    )
    return [fit(a[:, :, :3]), fit(a[:, :, [0, 1, 2, 4, 5, 6, 7, 8]])]


if __name__ == "__main__":
    with open("choice.json", "x") as f:
        json.dump(lock(), f)
