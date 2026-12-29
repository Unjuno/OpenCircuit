import csv, json, time
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

C = json.loads(Path("config.yaml").read_text())
N, V, T = [C[k] for k in ("calibration", "validation", "test")]
names = ["small", "large", "mean", "mlp", "attention", "both"]


def events(ok):
    return np.stack([ok[:, 3:] & ~ok[:, 2, None], ~ok[:, 3:] & ok[:, 2, None]], axis=2)


def choose(scores, threshold):
    gain = scores[:, :, 0] - scores[:, :, 1]
    return np.where(gain.max(1) > threshold, 3 + gain.argmax(1), 2)


def hit(ok, q):
    return ok[np.arange(len(q)), q]


def interval(diff):
    x = diff.reshape(-1, C["batch"]).mean(1)
    draws = np.random.default_rng(11).choice(x, (20000, len(x))).mean(1)
    return np.quantile(draws, [0.025 / 3, 1 - 0.025 / 3]).tolist()


def gate(features, cal, val):
    x = StandardScaler().fit(features[:N]).transform(features)
    target = events(cal)
    runs = []
    iterations = 0
    for seed in range(C["seeds"]):
        idx = np.random.default_rng(seed).integers(N, size=N)
        p = np.empty((V + T, 3, 2))
        for j, k in np.ndindex(3, 2):
            y = target[idx, j, k]
            if y.max() == y.min():
                p[:, j, k] = y.mean()
                continue
            model = LogisticRegression(C=0.02, max_iter=300).fit(x[idx], y)
            iterations += int(model.n_iter_[0])
            p[:, j, k] = model.predict_proba(x[N:])[:, 1]
        runs.append(p)
    scores = np.mean(runs, 0)
    cut = max(C["thresholds"], key=lambda c: (hit(val, choose(scores[:V], c)).sum(), c))
    return cut, scores[V:], [choose(r[V:], cut) for r in runs], iterations


def main():
    start = time.monotonic()
    d = dict(np.load("paths.npz"))
    ok = (d["pred"] == d["y"][:, None]).all(2)
    cal, val, test = ok[:N], ok[N : N + V], ok[-T:]
    q = {name: np.full(T, i) for i, name in enumerate(names)}
    q["random"] = np.random.default_rng(11).integers(2, 6, T)
    q["validation_donor"] = q[names[val[:, :2].sum(0).argmax()]]
    info = {}
    for mode, keys in [("output", "o"), ("internal", "osh")]:
        x = np.column_stack([d[k] for k in keys])
        cut, p, runs, it = gate(x, cal, val)
        q[mode] = choose(p, cut)
        acc = np.array([hit(test, r).mean() for r in runs])
        stats = dict(
            cut=cut,
            iterations=it,
            coefficients=60 * (x.shape[1] + 1),
            seeds=acc.tolist(),
            mean=acc.mean(),
            median=np.median(acc),
            sd=acc.std(),
            span=[acc.min(), acc.max()],
            wins=int((acc > test[:, :3].mean(0).max()).sum()),
        )
        for k, name in enumerate(["rescue", "harm"]):
            y = events(test)[:, :, k].ravel()
            s = p[:, :, k].ravel()
            stats[name] = dict(
                auc=roc_auc_score(y, s),
                ap=average_precision_score(y, s),
                brier=np.mean((s - y) ** 2),
                rate=y.mean(),
            )
        # Expected excess over additive single-circuit gains.
        gain = p[:, :, 0] - p[:, :, 1]
        estimate = gain[:, 2] - gain[:, 0] - gain[:, 1]
        actual = test.astype(int) @ np.array([0, 0, 1, -1, -1, 1])
        stats["interaction_mse"] = np.mean((estimate - actual) ** 2)
        stats["zero_interaction_mse"] = np.mean(actual**2)
        info[mode] = stats
    # Matched gate with native outputs as actions, including no-op.
    donor_ok = ok[:, [0, 1, 2, 0, 1, 2]]
    cut, p, _, it = gate(x, donor_ok[:N], donor_ok[N : N + V])
    q["native_router"] = choose(p, cut) % 3
    info["native_router"] = dict(cut=cut, iterations=it)
    base = test[:, 2]
    novel = ~test[:, :3].any(1)
    results = []
    for name, a in q.items():
        y = hit(test, a)
        pred = d["pred"][-T:][np.arange(T), a]
        results.append(
            dict(
                method=name,
                em=y.mean(),
                correct=y.sum(),
                rescue=(y & ~base).sum(),
                harm=(~y & base).sum(),
                net=int(y.sum() - base.sum()),
                exclusive=(y & novel).sum(),
                vs_best=y.mean() - test[:, :2].mean(0).max(),
                distinct=len(np.unique(pred, axis=0)),
                interventions=(a >= 3).sum(),
            )
        )
    with open("results.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
    with open("audit.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["item", *names, "output_choice", "internal_choice"])
        for i, row in enumerate(test):
            w.writerow([i, *row.astype(int), q["output"][i], q["internal"][i]])
    primary = hit(test, q["internal"]).astype(int)
    synergy = test.astype(int) @ np.array([0, 0, 1, -1, -1, 1])
    summary = dict(
        gates=info,
        eligible_exclusive=int(novel.sum()),
        baseline_correct=int(base.sum()),
        oracle=int(test[:, 2:].any(1).sum()),
        oracle_exclusive=int((novel & test[:, 3:].any(1)).sum()),
        interaction_mean=synergy.mean(),
        joint_only=int((test[:, 5] & ~test[:, 2:5].any(1)).sum()),
        simultaneous_ci={
            n: interval(primary - test[:, i]) for i, n in enumerate(names[:3])
        },
        prefixes=int(d["prefixes"].sum()),
        batch_seconds=float(d["seconds"].sum()),
        evaluation_seconds=time.monotonic() - start,
    )
    Path("summary.json").write_text(json.dumps(summary, indent=2))
    labels = [
        "small_m_input",
        "small_a_input",
        "large_m_input",
        "large_a_input",
        "small_m",
        "small_a",
        "large_m",
        "large_a",
        "delta_m",
        "delta_a",
    ]
    descriptors = {}
    for j, k in enumerate(labels):
        a = d["s"][-T:, j]
        descriptors[k] = dict(
            mean=float(a.mean()),
            sd=float(a.std()),
            quantiles=np.quantile(a, [0.1, 0.5, 0.9]).tolist(),
        )
    Path("descriptors.json").write_text(json.dumps(descriptors, indent=2))


if __name__ == "__main__":
    main()
