import numpy as np


def contrast(s):
    background = np.array([np.delete(s, i, axis=0) for i in range(len(s))])
    return s - np.logaddexp.reduce(background, axis=1) + np.log(
        len(s) - 1
    ), s - background.mean(1)
