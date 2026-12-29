import json, csv, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def select(gain, actions, cut):
    scores = gain[:, actions]
    return np.where(scores.max(1) > cut, np.array(actions)[scores.argmax(1)], 2)


def hits(ok, q):
    return ok[np.arange(len(q)), q]


def bounds(diff):
    clusters = diff.reshape(32, 32).mean(1)
    samples = np.random.default_rng(12).choice(clusters, (20000, 32)).mean(1)
    return np.quantile(samples, [0.025 / 6, 1 - 0.025 / 6]).tolist()


def main():
    start = time.monotonic()
    config = json.load(open("config.yaml"))
    d = np.load("paths.npz")
    x = d["features"]
    z = StandardScaler().fit(x[:1024]).transform(x)
    lp = d["logp"]
    ok = (d["pred"] == d["y"][:, None]).all(2)
    train = slice(1024)
    val = slice(1024, 1536)
    test = slice(1536, None)
    target = lp[train] - lp[train, 2, None]
    runs = []
    for seed in range(config["seeds"]):
        idx = np.random.default_rng(seed).integers(1024, size=1024)
        runs.append(Ridge(alpha=config["ridge"]).fit(z[idx], target[idx]).predict(z))
    gain = np.mean(runs, 0)
    names = ["small", "large", "mean", "transfer", "attenuation", "unrelated"]
    choices = {n: np.full(1024, i) for i, n in enumerate(names)}
    gates = {}
    for name, actions in [
        ("guided", [3]),
        ("damped", [4]),
        ("random_source", [5]),
        ("native", [0, 1]),
    ]:

        def value(c):
            return int(hits(ok[val], select(gain[val], actions, c)).sum())

        cut = max(config["thresholds"], key=lambda c: (value(c), c))
        gates[name] = dict(cut=cut, validation=[value(c) for c in config["thresholds"]])
        choices[name] = select(gain[test], actions, cut)
        scores = np.array(
            [hits(ok[test], select(r[test], actions, cut)).sum() for r in runs]
        )
        gates[name].update(
            counts=scores.tolist(),
            mean=scores.mean(),
            median=np.median(scores),
            sd=scores.std(),
            wins=int((scores > ok[test, :3].sum(0).max()).sum()),
        )
    truth = ok[test]
    base = truth[:, 2]
    novel = ~truth[:, :3].any(1)
    primary = hits(truth, choices["guided"]).astype(int)
    controls = ["small", "large", "mean", "damped", "random_source", "native"]
    cis = {k: bounds(primary - hits(truth, choices[k])) for k in controls}
    table = []
    for name, q in choices.items():
        y = hits(truth, q)
        table.append(
            dict(
                method=name,
                correct=y.sum(),
                rescue=(y & ~base).sum(),
                harm=(~y & base).sum(),
                exclusive=(novel & y).sum(),
                nonmean=(q != 2).sum(),
                first_nll=-lp[test][np.arange(1024), q].mean(),
            )
        )
    with open("results.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=table[0])
        w.writeheader()
        w.writerows(table)
    with open("audit.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["item", *names, *gates])
        for i, row in enumerate(truth):
            w.writerow([i, *row.astype(int), *[choices[k][i] for k in gates]])
    p = d["pred"][test]
    report = dict(
        gates=gates,
        intervals=cis,
        fixed_diagnostics={
            names[i]: bounds(truth[:, 3].astype(int) - truth[:, i]) for i in (2, 4, 5)
        },
        transfer_gain_mse=float(
            np.mean((gain[test, 3] - lp[test, 3] + lp[test, 2]) ** 2)
        ),
        zero_gain_mse=float(np.mean((lp[test, 3] - lp[test, 2]) ** 2)),
        success=all(v[0] > 0 for v in cis.values()) and bool((primary & novel).any()),
        eligible=int(novel.sum()),
        transfer_vs_attenuation_changes=int((p[:, 3] != p[:, 4]).any(1).sum()),
        unique_transfer=int((truth[:, 3] & novel & ~truth[:, 4:].any(1)).sum()),
        evaluation_seconds=time.monotonic() - start,
    )
    for name, s in [
        ("calibration", slice(32)),
        ("validation", slice(32, 48)),
        ("test", slice(48, None)),
    ]:
        m = int(d["prefixes"][s].sum())
        n = len(d["prefixes"][s]) * 32

        def cost(length):
            return 2 * (
                72 * (128**2 + 256**2) * length + (128 + 4 * 256) * 50304 + 128 * 256
            )

        report[name] = dict(
            seconds=float(d["seconds"][s].sum()),
            prefixes=m,
            prefill=n * cost(16),
            decode=m * cost(17),
        )
    Path("summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
