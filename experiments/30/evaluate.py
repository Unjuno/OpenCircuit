import csv, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, "../29")
from run import policy, scores, decide, audit


def predict(ref, p):
    q = decide(ref, p)
    test = p[512:]
    for j, name in enumerate(
        ["14m", "31m", "mean", "prior14", "prior31", "mlp", "prior"]
    ):
        if j != 5:
            q[name] = np.full(len(test), j)
    q["router"] = policy.select(test, policy.A, 0.02)
    q["single"] = policy.select(test, policy.A[:3], 0.02)
    return q


def main():
    start = time.monotonic()
    it, ref, (p,) = scores(["."])
    q = predict(ref, p)
    assert len(q) == 12
    np.savetxt(
        "choices.csv",
        np.column_stack(list(q.values())),
        header=",".join(q),
        comments="",
        delimiter=",",
        fmt="%d",
    )
    h = audit(".")[512:]
    hits = {k: policy.paired(h, v) for k, v in q.items()}
    original = hits["original"]
    novel = ~(hits["14m"] | hits["31m"] | hits["mean"])
    idx = np.random.default_rng(30).integers(256, size=(20000, 256))
    ci = {}
    with open("results.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "method",
                "colon_comma",
                "colon_newline",
                "equals_comma",
                "equals_newline",
                "total",
                "overrides",
                "rescued_vs_original",
                "lost_vs_original",
                "exclusive",
            ]
        )
        for name, y in hits.items():
            w.writerow(
                [
                    name,
                    *y.sum(0),
                    y.sum(),
                    (q[name] != q["separator"]).sum(),
                    (y & ~original).sum(),
                    (original & ~y).sum(),
                    (y & novel).sum(),
                ]
            )
            if name != "local_shift":
                d = (hits["local_shift"].astype(int) - y).mean(1)
                ci[name] = np.quantile(
                    d[idx].mean(1), [0.025 / 11, 1 - 0.025 / 11]
                ).tolist()
    summary = dict(
        seconds=time.monotonic() - start,
        iterations=it,
        intervals=ci,
        passed=bool(
            min(v[0] for v in ci.values()) > 0 and (novel & hits["local_shift"]).any()
        ),
    )
    Path("summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
