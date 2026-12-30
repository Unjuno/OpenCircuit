from pathlib import Path
import time, json, runpy
import numpy as np


def folds(seed):
    blocks = np.random.default_rng(seed).permutation(512).reshape(4, 128)
    for k, test in enumerate(blocks):
        val = blocks[(k + 1) % 4]
        a, b = blocks[(k + 2) % 4], blocks[(k + 3) % 4]
        yield (
            np.r_[a, b],
            np.r_[a, b + 512],
            np.r_[val, val + 512],
            np.r_[test, test + 512],
        )


def queries(table):
    return (2 * table[:, None] + np.arange(2)).ravel()


def main():
    start = time.monotonic()
    c = json.loads(Path("config.yaml").read_text())
    prev = runpy.run_path("../38/evaluate.py")
    gate = prev["gate"]
    x = np.load("../48/features.npz")["x"][640:, :10]
    h = np.loadtxt("../48/audit.csv", delimiter=",", skiprows=641, dtype=int)[
        :, :5
    ].astype(bool)
    assert x.shape == (2048, 10)
    steps = 0
    cuts = []
    pred = {}

    def record(name, ids, d):
        a = pred.setdefault(name, np.full(2048, -1))
        assert np.all(a[ids] == -1)
        a[ids] = d

    for colon, mixed, val, test in folds(c["seed"]):
        v, q = map(queries, [val, test])
        y = h[v].reshape(2, 128, 2, 5).all(2)[:, :, :3]
        best = y.sum(1).argmax(1)
        record("format", q, np.repeat(best, 256))
        for name, train in [("colon", colon), ("mixed", mixed)]:
            t = queries(train)
            z = np.r_[t, v, q]
            runs, it = prev["train"](x[z], h[t], 10)
            steps += it
            probs = runs.mean(0)
            pv, p = probs[: len(v)], probs[len(v) :]
            cut = gate.tune(pv, h[v], 4, c["cuts"])
            cuts.append(cut)
            for suffix, margin in [("locked", 0.1), ("zero", 0), ("tuned", cut)]:
                record(name + "_" + suffix, q, gate.choose(p, 4, margin))
            record(name + "_native", q, gate.choose(p, 3, 0))
    out = np.column_stack(list(pred.values()))
    assert (out >= 0).all()
    np.savetxt(
        "choices.csv", out, delimiter=",", header=",".join(pred), fmt="%d", comments=""
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(
                iterations=steps,
                cuts=cuts,
                seconds=time.monotonic() - start,
                numpy=np.__version__,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
