import numpy as np


def first(x):
    diff = x[:, 1:] != x[:, :1]
    return np.where(diff.any(2), diff.argmax(2) + 1, 8)
