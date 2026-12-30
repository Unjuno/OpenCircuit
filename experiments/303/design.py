import numpy as np


def select(g):
    order = np.argsort(g, kind="stable")
    ids = order[:8]
    rng = np.random.default_rng(303)
    random = []
    for l in sorted(set(ids // 9)):
        random.extend(
            (9 * l + rng.choice(9, (ids // 9 == l).sum(), replace=False)).tolist()
        )
    return dict(selected=ids.tolist(), opposite=order[-8:].tolist(), random=random)
