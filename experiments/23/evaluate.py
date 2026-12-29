import csv, json, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

C = json.loads(Path("config.yaml").read_text())
A = [2, 3, 4, 6]
N = C["train_tables"] * 8
V = C["validation_tables"] * 8


def paired(h, q):
    return h[np.arange(len(q)), q].reshape(-1, 4, 2).all(2)


def select(p, actions, c):
    best = p[:, : len(actions)].argmax(1)
    gain = p[np.arange(len(best)), best] - p[:, 0]
    return np.where(gain > c, np.array(actions)[best], 2)


def tune(h, p, actions):
    def rank(c):
        q = select(p, actions, c)
        return (paired(h, q).sum(), (q == 2).sum(), c)

    return max(C["thresholds"], key=rank)


def train(x, h):
    z = StandardScaler().fit(x[:N]).transform(x)
    predictions = []
    it = 0
    for seed in range(C["seeds"]):
        ids = np.random.default_rng(seed).integers(N // 8, size=N // 8)
        i = (ids[:, None] * 8 + np.arange(8)).flatten()
        scores = []
        for a in A:
            model = LogisticRegression(C=C["C"], max_iter=500).fit(z[i], h[i, a])
            it += int(model.n_iter_[0])
            scores.append(model.predict_proba(z[N:])[:, 1])
        predictions.append(np.stack(scores, 1))
    return np.array(predictions), it


def interval(d, idx):
    return np.quantile(d[idx].mean(1), [0.025 / 9, 1 - 0.025 / 9]).tolist()


def main():
    start = time.monotonic()
    ok = np.loadtxt("audit.csv", delimiter=",", skiprows=1, dtype=int).astype(bool)
    x = np.load("states.npz")["x"]
    assert x.shape == (4096, 384) and ok.shape == (4096, 7)
    runs, it = train(x, ok[:N])
    scores = runs.mean(0)
    h = ok[N + V :]
    choices = {
        n: np.full(len(h), a)
        for n, a in zip(
            ["14m", "31m", "mean", "prior14", "prior31", "prior"], [0, 1, 2, 3, 4, 6]
        )
    }
    choices["separator"] = np.tile([6, 6, 4, 4, 6, 6, 4, 4], len(h) // 8)
    report = dict(iterations=it)
    for name, actions in [("single", A[:3]), ("router", A)]:
        c = tune(ok[N : N + V], scores[:V], actions)
        choices[name] = select(scores[V:], actions, c)
        seeds = np.array([paired(h, select(p[V:], actions, c)).sum() for p in runs])
        report[name] = dict(
            cut=c,
            counts=seeds.tolist(),
            mean=seeds.mean(),
            median=np.median(seeds),
            sd=seeds.std(),
            span=[int(seeds.min()), int(seeds.max())],
        )
    np.savetxt(
        "choices.csv",
        np.column_stack(list(choices.values())),
        delimiter=",",
        header=",".join(choices),
        comments="",
        fmt="%d",
    )
    hits = {k: paired(h, q) for k, q in choices.items()}
    novel = ~(hits["14m"] | hits["31m"] | hits["mean"])
    base = hits["mean"]
    idx = np.random.default_rng(23).integers(256, size=(20000, 256))
    ci = {}
    with open("results.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "policy",
                "colon_comma",
                "colon_newline",
                "equals_comma",
                "equals_newline",
                "total",
                "rescue",
                "harm",
                "exclusive",
                "mean_queries",
            ]
        )
        for n, y in hits.items():
            w.writerow(
                [
                    n,
                    *y.sum(0),
                    y.sum(),
                    (y & ~base).sum(),
                    (base & ~y).sum(),
                    (novel & y).sum(),
                    (choices[n] == 2).sum(),
                ]
            )
            if n != "router":
                ci[n] = interval((hits["router"].astype(int) - y).mean(1), idx)
    margin = hits["prior31"].astype(int) - hits["prior14"]
    interaction = (margin[:, 1::2] - margin[:, ::2]).mean(1)
    report.update(
        intervals=ci,
        interaction=interaction.mean(),
        interaction_interval=interval(interaction, idx),
        passed=bool(
            min(v[0] for v in ci.values()) > 0 and (novel & hits["router"]).any()
        ),
        seconds=time.monotonic() - start,
    )
    Path("summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
