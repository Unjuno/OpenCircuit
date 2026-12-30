import numpy as np
import csv, json, time
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def choose(p, alt, cut):
    a = np.array([0, 1, 2, alt])[p[:, [0, 1, 2, alt]].argmax(1)]
    return np.where(p[np.arange(len(p)), a] - p[:, 0] > cut, a, 0)


def paired(h, q):
    return h[np.arange(len(q)), q].reshape(-1, 2).all(1)


def tune(p, h, alt, cuts):
    def rank(c):
        q = choose(p, alt, c)
        return paired(h, q).sum(), (q == 0).sum(), c

    return max(cuts, key=rank)


def main():
    start = time.monotonic()
    config = json.load(open("config.yaml"))
    ok = np.loadtxt("audit.csv", delimiter=",", skiprows=1, dtype=int).astype(bool)
    x = np.load("features.npz")["x"]
    assert ok.shape == (1024, 5) and x.shape == (1024, 10)
    x = StandardScaler().fit(x[:512]).transform(x)
    runs = []
    it = 0
    for seed in range(config["seeds"]):
        tables = np.random.default_rng(seed).integers(256, size=256)
        idx = (2 * tables[:, None] + np.arange(2)).flatten()
        probs = []
        for i in range(5):
            m = LogisticRegression(C=0.1, max_iter=300).fit(x[idx], ok[idx, i])
            it += int(m.n_iter_[0])
            probs.append(m.predict_proba(x[512:])[:, 1])
        runs.append(np.stack(probs, 1))
    p = np.mean(runs, 0)
    test = ok[640:]
    q = {
        n: np.full(len(test), i)
        for i, n in enumerate(["14m", "31m", "mean", "weighted", "transfer"])
    }
    stats = {}
    for name, alt in [("native", 3), ("full", 4)]:
        cut = tune(p[:128], ok[512:640], alt, config["thresholds"])
        q[name] = choose(p[128:], alt, cut)
        a = np.array([paired(test, choose(r[128:], alt, cut)).sum() for r in runs])
        stats[name] = dict(
            cut=cut,
            counts=a.tolist(),
            mean=a.mean(),
            sd=a.std(),
            median=np.median(a),
            wins=int(
                (
                    a > max(paired(test, q[n]).sum() for n in ["14m", "31m", "mean"])
                ).sum()
            ),
        )
    np.savetxt(
        "choices.csv",
        np.stack([q["native"], q["full"]], 1),
        header="native,full",
        delimiter=",",
        comments="",
        fmt="%d",
    )
    hits = {n: paired(test, a) for n, a in q.items()}
    novel = ~(hits["14m"] | hits["31m"] | hits["mean"])
    idx = np.random.default_rng(37).integers(192, size=(20000, 192))
    ci = {}
    with open("results.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "policy",
                "paired",
                "rescue_vs_14m",
                "harm_vs_14m",
                "exclusive",
                "default_queries",
                "transfer_queries",
            ]
        )
        for name, y in hits.items():
            w.writerow(
                [
                    name,
                    y.sum(),
                    (y & ~hits["14m"]).sum(),
                    (~y & hits["14m"]).sum(),
                    (y & novel).sum(),
                    (q[name] == 0).sum(),
                    (q[name] == 4).sum(),
                ]
            )
            if name not in ["weighted", "full"]:
                d = hits["full"].astype(int) - y
                ci[name] = np.quantile(d[idx].mean(1), [0.005, 0.995]).tolist()
    report = dict(
        stats=stats,
        intervals=ci,
        passed=bool(
            (hits["full"] & novel).any() and min(v[0] for v in ci.values()) > 0
        ),
        query_oracle=int(test[:, [0, 1, 2, 4]].any(1).reshape(-1, 2).all(1).sum()),
        iterations=it,
        seconds=time.monotonic() - start,
    )
    Path("summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
