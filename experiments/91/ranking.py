import torch as t


def candidates(prompt):
    assert prompt.shape[1] == 20
    return t.stack([prompt[:, j : j + 3] for j in (2, 8, 14)], 1)


def rank(scores):
    assert scores.shape[1:] == (3, 5, 3)
    return scores.sum(-1).argmax(1)


def prefer_full(scores):
    def gap(z):
        top = z.topk(2, dim=1).values
        return top[:, 0] - top[:, 1]

    return gap(scores.sum(-1)) > gap(scores[:, :, :, 0])
