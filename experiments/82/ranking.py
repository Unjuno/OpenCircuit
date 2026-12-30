import torch as t


def candidates(prompt):
    assert prompt.shape[1] == 20
    return t.stack([prompt[:, j : j + 3] for j in (2, 8, 14)], 1)


def rank(scores):
    assert scores.shape[1:] == (3, 7, 3)
    return scores.sum(-1).argmax(1)
