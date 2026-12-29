import csv, json, time
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

config = json.loads(Path("config.yaml").read_text())
groups = {"branch": [3, 4, 5, 6], "unrelated": [9, 10, 11, 12], "native": [0, 1, 7, 8]}


def fit(x, ok, actions):
    scores = np.zeros((10, len(x) - 1024, 4, 2))
    steps = 0
    heads = 0
    for j, a in enumerate(actions):
        design = x[:, [0, 1, 2, a]].reshape(len(x), -1)
        z = StandardScaler().fit(design[:1024]).transform(design)
        for seed in range(10):
            idx = np.random.default_rng(seed).integers(1024, size=1024)
            for k, y in enumerate([ok[idx, a] & ~ok[idx, 2], ~ok[idx, a] & ok[idx, 2]]):
                if y.min() == y.max():
                    scores[seed, :, j, k] = y.mean()
                else:
                    m = LogisticRegression(C=0.05, max_iter=300).fit(z[idx], y)
                    steps += int(m.n_iter_[0])
                    heads += 1
                    scores[seed, :, j, k] = m.predict_proba(z[1024:])[:, 1]
    return scores, steps, heads


def choose(s, actions, cut):
    g = s[:, :, 0] - s[:, :, 1]
    return np.where(g.max(1) > cut, np.array(actions)[g.argmax(1)], 2)


def hits(h, q):
    return h[np.arange(len(h)), q]


def tune(s, h, actions):
    def value(c):
        q = choose(s, actions, c)
        return (int(hits(h, q).sum()), -int((q != 2).sum()), c)

    return max(map(value, config["thresholds"]))[-1]


def main():
    start = time.monotonic()
    ok = np.loadtxt("audit.csv", skiprows=1, delimiter=",", dtype=int).astype(bool)
    x = np.load("features.npz")["x"]
    assert x.shape == (2560, 13, 5) and ok.shape == x.shape[:2]
    h = ok[1536:]
    q = {n: np.full(1024, i) for i, n in enumerate(["14m", "31m", "mean"])}
    stats = {}
    for name, actions in groups.items():
        runs, it, count = fit(x, ok[:1024], actions)
        s = runs.mean(0)
        cut = tune(s[:512], ok[1024:1536], actions)
        q[name] = choose(s[512:], actions, cut)
        y = h[:, actions]
        scores = np.array([hits(h, choose(r[512:], actions, cut)).sum() for r in runs])
        report = dict(
            cut=cut,
            iterations=it,
            heads=count,
            seeds=scores.tolist(),
            mean=scores.mean(),
            median=np.median(scores),
            sd=scores.std(),
            wins=int((scores > h[:, :3].sum(0).max()).sum()),
            oracle=int((y.any(1) | h[:, 2]).sum()),
            exclusive_available=int((y.any(1) & ~h[:, :3].any(1)).sum()),
        )
        for k, truth in enumerate([y & ~h[:, 2, None], ~y & h[:, 2, None]]):
            p = s[512:, :, k].flatten()
            truth = truth.flatten()
            report[["rescue", "harm"][k]] = dict(
                rate=truth.mean(),
                brier=np.mean((p - truth) ** 2),
                auc=roc_auc_score(truth, p) if truth.any() else None,
                ap=average_precision_score(truth, p) if truth.any() else None,
            )
        stats[name] = report
    np.savetxt(
        "choices.csv",
        np.column_stack([q[g] for g in groups]),
        fmt="%d",
        delimiter=",",
        header=",".join(groups),
        comments="",
    )
    primary = hits(h, q["branch"])
    idx = np.random.default_rng(17).integers(32, size=(20000, 32))
    ci = {}
    base = h[:, 2]
    novel = ~h[:, :3].any(1)
    with open("results.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["policy", "hits", "rescue", "harm", "exclusive", "nonmean"])
        for n, a in q.items():
            y = hits(h, a)
            w.writerow(
                [
                    n,
                    y.sum(),
                    (y & ~base).sum(),
                    (~y & base).sum(),
                    (y & novel).sum(),
                    (a != 2).sum(),
                ]
            )
            if n != "branch":
                d = (primary.astype(int) - y).reshape(32, 32).mean(1)
                ci[n] = np.quantile(d[idx].mean(1), [0.005, 0.995]).tolist()
    summary = dict(
        stats=stats,
        intervals=ci,
        eligible=int(novel.sum()),
        passed=bool((primary & novel).any() and min(v[0] for v in ci.values()) > 0),
        seconds=time.monotonic() - start,
    )
    Path("summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
