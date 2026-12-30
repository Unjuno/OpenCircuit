import numpy as np, json, sys
from pathlib import Path


def decompose(a, b, m):
    union = a | b
    return np.column_stack([union, m, m & ~union, union & ~m])


def load():
    y = np.loadtxt("../281/tables.csv", delimiter=",", dtype=int)[:, 26:]
    p = np.loadtxt("../281/generated.csv", delimiter=",", dtype=int).reshape(320, 9, 3)
    return (p == y[:, None]).all(2)
