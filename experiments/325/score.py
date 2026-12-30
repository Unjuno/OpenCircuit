import numpy as np


def plan(words):
    nodes = sorted(
        {tuple(w[:i]) for w in words for i in range(len(w))}, key=lambda x: (len(x), x)
    )
    return nodes, [
        [(nodes.index(tuple(w[:i])), v) for i, v in enumerate(w)] for w in words
    ]


def total(scores, edges):
    return np.array(
        [
            [sum(scores[i][v] for i, v in e), sum(scores[i][v] for i, v in e[:-1])]
            for e in edges
        ]
    )
