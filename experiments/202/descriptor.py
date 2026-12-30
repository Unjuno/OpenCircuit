import torch as t


def describe(attention):
    # For a given lag align each query position with one earlier key.
    n = attention.shape[-1]
    feats = []
    for size in range(1, 9):
        q = t.arange(n - size, n)[:, None]
        keys = q - t.arange(size, n - size + 1)[None, :]
        a = attention[:, :, q, keys]
        feats.append(a.mean(2).amax(2))
    return t.stack(feats, -1).flatten(1)
