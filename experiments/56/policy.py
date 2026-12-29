import time, json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def select(p, cut):
    best = p.argmax(1)
    gain = p[np.arange(len(p)), best] - p[:, 0]
    return np.where(gain > cut, best, 0)


def rules(h):
    ids = h.reshape(64, 2, 2, 5).all(2).sum(0).argmax(1)
    return np.array(
        [np.repeat(ids[order], 2) for order in ([0, 1, 0, 1], [0, 1, 1, 0])]
    ).T


def main():
    start = time.monotonic()
    c = json.loads(Path("config.yaml").read_text())
    h = np.loadtxt(
        "audit.csv",
        delimiter=",",
        skiprows=1,
        max_rows=768,
        usecols=range(5),
        dtype=int,
    )
    x = np.loadtxt("audit.csv", delimiter=",", skiprows=1, usecols=range(5, 15))
    assert x.shape == (2816, 10)
    z = StandardScaler().fit(x[:512]).transform(x)
    steps = 0
    scores = []
    for seed in range(10):
        tables = np.random.default_rng(seed).integers(128, size=128)
        idx = (4 * tables[:, None] + np.arange(4)).flatten()
        columns = []
        for k in range(5):
            m = LogisticRegression(C=0.1, max_iter=300).fit(z[idx], h[idx, k])
            steps += int(m.n_iter_[0])
            columns.append(m.predict_proba(z[512:])[:, 1])
        scores.append(np.stack(columns, 1))
    p = np.mean(scores, 0)

    def rank(cut):
        d = select(p[:256], cut)
        y = h[512:][np.arange(256), d].reshape(-1, 2).all(1)
        return y.sum(), (d == 0).sum(), cut

    cut = max(c["cuts"], key=rank)
    q = select(p[256:], cut)
    out = np.column_stack([q, np.tile(rules(h[512:]), (256, 1))])
    np.savetxt(
        "choices.csv",
        out,
        fmt="%d",
        delimiter=",",
        header="gate,separator,ending",
        comments="",
    )
    Path("fit.json").write_text(
        json.dumps(
            dict(cut=cut, iterations=steps, seconds=time.monotonic() - start), indent=2
        )
    )


if __name__ == "__main__":
    main()
