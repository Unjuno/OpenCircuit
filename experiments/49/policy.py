import json, time
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def select(gap, cut):
    return np.where(gap > cut, 3, 0)


def tune(gap, h, cuts):
    def rank(c):
        d = select(gap, c)
        hit = h[np.arange(len(d)), d].reshape(-1, 2).all(1)
        return hit.sum(), (d == 0).sum(), c

    return max(cuts, key=rank)


def main():
    start = time.monotonic()
    c = json.loads(Path("config.yaml").read_text())
    features = np.loadtxt(
        "audit.csv", delimiter=",", skiprows=1, usecols=(8, 9, 10, 11)
    )
    n = 2 * c["fit"]
    val = 2 * c["validation"]
    h = np.loadtxt(
        "audit.csv",
        delimiter=",",
        skiprows=1,
        max_rows=n + val,
        usecols=(0, 2, 4, 6),
        dtype=int,
    )
    x = StandardScaler().fit(features[:n]).transform(features)
    steps = 0
    scores = []
    for seed in range(10):
        t = np.random.default_rng(seed).integers(n // 2, size=n // 2)
        idx = (2 * t[:, None] + np.arange(2)).flatten()
        ps = []
        for k in (0, 3):
            m = LogisticRegression(C=0.1, max_iter=300).fit(x[idx], h[idx, k])
            steps += int(m.n_iter_[0])
            ps.append(m.predict_proba(x[n:])[:, 1])
        scores.append(ps)
    p = np.mean(scores, axis=0)
    gap = p[1] - p[0]
    cut = tune(gap[:val], h[n:], c["cuts"])
    q = select(gap[val:], cut)
    np.savetxt(
        "choices.csv",
        np.column_stack([q, p[:, val:].T]),
        delimiter=",",
        header="action,p_base,p_transfer",
        comments="",
        fmt=["%d", "%.17g", "%.17g"],
    )
    Path("fit.json").write_text(
        json.dumps(
            dict(cut=cut, steps=steps, seconds=time.monotonic() - start), indent=2
        )
    )


if __name__ == "__main__":
    main()
