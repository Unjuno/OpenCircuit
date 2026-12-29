import numpy as np


def bounds(u, v, target, tol):
    # w * u + (1-w) * v. Each competitor imposes one half-line.
    a, b = [z.astype(float) - float(z[target]) for z in (u, v)]
    slope = a - b
    pos, neg = slope > 0, slope < 0
    lo = max(0.0, np.max((tol - b[neg]) / slope[neg], initial=-np.inf))
    hi = min(1.0, np.min((tol - b[pos]) / slope[pos], initial=np.inf))
    if (b[slope == 0] > tol).any():
        return 1.0, 0.0
    return lo, hi
