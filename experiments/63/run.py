import json, time
from pathlib import Path
import numpy as np


def magnitude(a):
    p = a[:, :24].reshape(-1, 8, 3)[:, :, 2]
    return np.abs(p[:, 7] - p[:, 4] - p[:, 5] + p[:, 3])


def estimate(x, y, z):
    design = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    return np.maximum(0, beta[0] + beta[1] * z), beta


def main():
    start = time.monotonic()
    path = "../62/audit.csv"
    x = np.abs(np.loadtxt(path, delimiter=",", skiprows=1, usecols=24))
    y = magnitude(np.loadtxt(path, delimiter=",", skiprows=1, max_rows=512))
    pred, beta = estimate(x[:512], y, x[512:])
    np.savetxt("choices.csv", pred, fmt="%.17g", header="magnitude", comments="")
    Path("environment.json").write_text(
        json.dumps(
            dict(
                numpy=np.__version__,
                seconds=time.monotonic() - start,
                coefficients=beta.tolist(),
                baseline=y.mean(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
