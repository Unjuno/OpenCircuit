import sys, json, csv, time, importlib.util
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location("policy", "../23/evaluate.py")
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


def fallback(n):
    return np.tile([6, 6, 4, 4, 6, 6, 4, 4], n // 8)


def override(p, cut):
    baseline = fallback(len(p))
    pred = p.argmax(1)
    ref = np.where(baseline == 6, 3, 2)
    gain = p.max(1) - p[np.arange(len(p)), ref]
    return np.where(gain > cut, np.array(policy.A)[pred], baseline)


def audit(folder):
    return np.loadtxt(
        folder + "/audit.csv", delimiter=",", skiprows=1, dtype=int
    ).astype(bool)


def main():
    start = time.monotonic()
    old = audit("../23")[:2048]
    val = old[1536:]
    x = np.vstack([np.load("../23/states.npz")["x"][:2048], np.load("states.npz")["x"]])
    runs, it = policy.train(x, old[:1536])
    s = runs.mean(0)
    v, p = s[:512], s[512:]

    def rank(c):
        q = override(v, c)
        return (int(policy.paired(val, q).sum()), int((q == fallback(len(v))).sum()), c)

    grid = policy.C["thresholds"]
    cut = max(grid, key=rank)
    assert all(policy.tune(val, v, a) == 0.02 for a in (policy.A, policy.A[:3]))
    q = {
        name: np.full(len(p), i)
        for name, i in [("14m", 0), ("31m", 1), ("mean", 2), ("prior", 6)]
    }
    q.update(
        separator=fallback(len(p)),
        router=policy.select(p, policy.A, 0.02),
        single=policy.select(p, policy.A[:3], 0.02),
        fixed=override(p, 0.05),
        hybrid=override(p, cut),
    )
    np.savetxt(
        "choices.csv",
        np.column_stack(list(q.values())),
        delimiter=",",
        header=",".join(q),
        comments="",
        fmt="%d",
    )
    h = audit(".")
    ys = {name: policy.paired(h, a) for name, a in q.items()}
    ref = ys["separator"]
    novel = ~(ys["14m"] | ys["31m"] | ys["mean"])
    idx = np.random.default_rng(25).integers(256, size=(20000, 256))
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
                "rescue_vs_rule",
                "harm_vs_rule",
                "exclusive",
                "changed_queries",
            ]
        )
        for name, y in ys.items():
            w.writerow(
                [
                    name,
                    *y.sum(0),
                    y.sum(),
                    (y & ~ref).sum(),
                    (~y & ref).sum(),
                    (novel & y).sum(),
                    (q[name] != q["separator"]).sum(),
                ]
            )
            if name not in ("fixed", "hybrid"):
                d = (ys["hybrid"].astype(int) - y).mean(1)
                ci[name] = np.quantile(
                    d[idx].mean(1), [0.025 / 7, 1 - 0.025 / 7]
                ).tolist()
    result = dict(
        cut=cut,
        validation=[rank(c) for c in grid],
        iterations=it,
        intervals=ci,
        passed=bool(
            min(v[0] for v in ci.values()) > 0 and (novel & ys["hybrid"]).any()
        ),
        seconds=time.monotonic() - start,
    )
    Path("summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
