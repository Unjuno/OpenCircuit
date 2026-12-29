from pathlib import Path
import time, json, hashlib
import numpy as np
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def decisions(x, m):
    z = (x - np.array(m["mean"])) / np.array(m["scale"])
    params = np.array(m["coefficients"])
    p = expit(z @ params[:, :-1].T + params[:, -1]).reshape(len(x), 10, 5).mean(1)
    best = p.argmax(1)
    return np.where(p[np.arange(len(x)), best] - p[:, 0] > m["cut"], best, 0)


def check(m):
    old = np.loadtxt(
        "../56/audit.csv", skiprows=769, delimiter=",", usecols=range(5, 15)
    )
    q = np.loadtxt("../56/choices.csv", skiprows=1, delimiter=",", usecols=0, dtype=int)
    assert np.array_equal(decisions(old, m), q)


def main():
    start = time.monotonic()
    old = np.loadtxt("../56/audit.csv", skiprows=1, delimiter=",", max_rows=512)
    scaler = StandardScaler().fit(old[:, 5:])
    z = scaler.transform(old[:, 5:])
    params = []
    steps = 0
    for seed in range(10):
        rows = np.random.default_rng(seed).integers(128, size=128)
        idx = (4 * rows[:, None] + np.arange(4)).flatten()
        for k in range(5):
            m = LogisticRegression(C=0.1, max_iter=300).fit(z[idx], old[idx, k])
            params.append(np.r_[m.coef_.ravel(), m.intercept_].tolist())
            steps += int(m.n_iter_[0])
    data = dict(
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        coefficients=params,
        cut=json.loads(Path("../56/fit.json").read_text())["cut"],
    )
    check(data)
    snapshot = json.dumps(data).encode()
    Path("incumbent.json").write_bytes(snapshot)
    Path("freeze.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                iterations=steps,
                sha256=hashlib.sha256(snapshot).hexdigest(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
