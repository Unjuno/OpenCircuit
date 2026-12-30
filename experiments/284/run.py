import numpy as np, json
from pathlib import Path


def choose(p, z, order):
    score = z.sum(2)

    def best(s, ids):
        return np.array(ids)[s[:, ids].argmax(1)]

    support = (p[:, :, None, :] == p[:, None, :, :]).all(3).sum(2)
    return dict(
        confidence=best(score, order),
        vote=best(
            np.where(support == support.max(1, keepdims=True), score, -np.inf), order
        ),
        pair=best(score, order[:2]),
    )


def slot_policy(h, slots, fold, order):
    out = np.empty(len(h), dtype=int)
    for i in np.unique(fold):
        for s in np.unique(slots):
            counts = h[(fold != i) & (slots == s)].sum(0)
            out[(fold == i) & (slots == s)] = order[counts[order].argmax()]
    return out
