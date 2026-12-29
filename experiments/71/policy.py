import time, json, hashlib
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from freeze import check, decisions


def events(h, d):
    a = h[np.arange(len(h)), d]
    b = h[:, 7]
    return np.column_stack([b & ~a, a & ~b])


def tune(gap, dev, d, cuts):
    def rank(c):
        actions = np.where(gap > c, 7, d)
        hits = dev[np.arange(len(dev)), actions].reshape(-1, 2).all(1)
        return hits.sum(), (actions != 7).sum(), c

    return max(cuts, key=rank)


def main():
    start = time.monotonic()
    snapshot = Path("incumbent.json").read_bytes()
    assert (
        hashlib.sha256(snapshot).hexdigest()
        == json.loads(Path("freeze.json").read_text())["sha256"]
    )
    m = json.loads(snapshot)
    check(m)
    f = np.loadtxt("audit.csv", skiprows=1, delimiter=",", usecols=range(16, 33))
    assert f.shape == (3584, 17)
    ids = decisions(f[:, :10], m)
    d = np.array([0, 1, 4, 5, 6])[ids]
    r = np.arange(len(f))
    features = np.column_stack(
        [f[r, 2 * ids], f[r, 2 * ids + 1], f[:, 10:12], f[r, 12 + ids]]
    )
    h = np.loadtxt(
        "audit.csv",
        skiprows=1,
        max_rows=1536,
        delimiter=",",
        usecols=range(8),
        dtype=int,
    ).astype(bool)
    labels = events(h[:1024], d[:1024])
    x = StandardScaler().fit(features[:1024]).transform(features)
    steps = 0
    constant = 0
    runs = []
    for seed in range(10):
        t = np.random.default_rng(seed).integers(128, size=128)
        idx = (8 * t[:, None] + np.arange(8)).flatten()
        columns = []
        for y in labels.T:
            if np.unique(y[idx]).size == 1:
                columns.append(np.full(2560, float(y[idx[0]])))
                constant += 1
            else:
                model = LogisticRegression(C=0.1, max_iter=300).fit(x[idx], y[idx])
                columns.append(model.predict_proba(x[1024:])[:, 1])
                steps += int(model.n_iter_[0])
        runs.append(np.column_stack(columns))
    p = np.mean(runs, axis=0)
    gap = p[:, 0] - p[:, 1]
    cuts = json.loads(Path("config.yaml").read_text())["cuts"]
    cut = tune(gap[:512], h[1024:], d[1024:1536], cuts)
    test = d[1536:]
    actions = np.where(gap[512:] > cut, 7, test)
    np.savetxt(
        "choices.csv",
        np.column_stack([test, actions, p[512:]]),
        delimiter=",",
        header="old,new,rescue,harm",
        fmt=["%d", "%d", "%.17g", "%.17g"],
        comments="",
    )
    assert Path("incumbent.json").read_bytes() == snapshot
    Path("fit.json").write_text(
        json.dumps(
            dict(
                cut=cut,
                steps=steps,
                constant=constant,
                fit_events=labels.sum(0).tolist(),
                seconds=time.monotonic() - start,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
