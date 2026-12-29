import torch as t


def last(logits, separator):
    masked = logits.clone()
    masked.scatter_(1, separator[:, None], -t.inf)
    return masked.argmax(1)
