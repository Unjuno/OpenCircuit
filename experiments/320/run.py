import numpy as np


def audit(paths, controls, past):
    solved = paths.any(1)
    unique = solved & ~controls.any(1)
    return [
        int(v.sum())
        for v in (
            solved,
            unique,
            ~solved & ~past,
            ~solved & past,
            solved | controls.any(1),
        )
    ]
