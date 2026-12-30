import sys, json, csv, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import importlib.util

spec = importlib.util.spec_from_file_location("gate", "../37/evaluate.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def train(x, h, d):
    x = x[:, :d]
    z = StandardScaler().fit(x[:512]).transform(x)
    it = 0
    runs = []
    for seed in range(10):
        tables = np.random.default_rng(seed).integers(256, size=256)
        idx = (2 * tables[:, None] + np.arange(2)).flatten()
        cols = []
        for k in range(5):
            m = LogisticRegression(C=0.1, max_iter=300).fit(z[idx], h[idx, k])
            it += int(m.n_iter_[0])
            cols.append(m.predict_proba(z[512:])[:, 1])
        runs.append(np.stack(cols, 1))
    return np.stack(runs), it


def main():
    start = time.monotonic()
    h = np.loadtxt("../37/audit.csv", delimiter=",", skiprows=1, dtype=int)[
        :640
    ].astype(bool)
    x = np.vstack(
        [np.load("../37/features.npz")["x"][:640], np.load("features.npz")["x"]]
    )
    assert x.shape == (1152, 10)
    cuts = json.load(open("config.yaml"))["thresholds"]
    q = {name: np.full(512, i) for i, name in enumerate(["14m", "31m", "mean"])}
    info = {}
    for d, names in [(8, ["native", "action_only"]), (10, ["feature_only", "full"])]:
        runs, it = train(x, h, d)
        info[str(d)] = it
        p = runs.mean(0)
        for name, alt in zip(names, [3, 4]):
            cut = gate.tune(p[:128], h[512:], alt, cuts)
            if d == 10:
                assert cut == (0.01 if alt == 3 else 0.1)
            q[name] = gate.choose(p[128:], alt, cut)
            info[name] = dict(cut=cut)
    np.savetxt(
        "choices.csv",
        np.column_stack(list(q.values())),
        delimiter=",",
        header=",".join(q),
        comments="",
        fmt="%d",
    )
    test = np.loadtxt("audit.csv", delimiter=",", skiprows=1, dtype=int).astype(bool)
    y = {k: gate.paired(test, a) for k, a in q.items()}
    novel = ~(y["14m"] | y["31m"] | y["mean"])
    unavailable = ~test[:, :4].any(1).reshape(-1, 2).all(1)
    idx = np.random.default_rng(38).integers(256, size=(20000, 256))
    ci = {}
    with open("results.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "method",
                "hits",
                "rescue_vs_14m",
                "harm_vs_14m",
                "exclusive",
                "transfer_queries",
                "exclusive_with_transfer",
                "requires_transfer",
            ]
        )
        for k, a in q.items():
            used = a == 4
            w.writerow(
                [
                    k,
                    y[k].sum(),
                    (y[k] & ~y["14m"]).sum(),
                    (~y[k] & y["14m"]).sum(),
                    (y[k] & novel).sum(),
                    used.sum(),
                    (y[k] & novel & used.reshape(-1, 2).any(1)).sum(),
                    (y[k] & unavailable).sum(),
                ]
            )
            if k != "full":
                d = y["full"].astype(int) - y[k]
                ci[k] = np.quantile(d[idx].mean(1), [0.025 / 6, 1 - 0.025 / 6]).tolist()
    Path("summary.json").write_text(
        json.dumps(
            dict(
                info=info,
                intervals=ci,
                passed=bool(
                    min(v[0] for v in ci.values()) > 0 and (y["full"] & novel).any()
                ),
                seconds=time.monotonic() - start,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
