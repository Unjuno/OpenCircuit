import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score


def select(a):
    best = 1 + a[:, :, 1:, 0].argmax(2)
    return np.stack(
        [a[:, :, 0], a[:, :, 1], a[np.arange(8)[:, None], np.arange(7), best]], 2
    )


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../85/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1).reshape(8, 7, 5, 9)
    assert np.isfinite(a).all() and np.isin(a[..., [4, 8]], [0, 1]).all()
    threshold = json.loads(Path("../97/summary.json").read_text())["threshold"]
    test = select(a)
    act = test[..., 0] > threshold
    b = test[..., 1:5]
    v = test[..., 5:9]
    y = np.where(act[..., None], v, b)
    idx = np.random.default_rng(9801).integers(8, size=(20000, 8))
    effects = dict(
        base=(y - b)[:, :, ::2, :3].mean((1, 2, 3)),
        self=(y - v)[:, :, ::2, :3].mean((1, 2, 3)),
        rate=act[:, :, 0].mean(1) - act[:, :, 2].mean(1),
    )
    ci = {
        k: np.quantile(d[idx].mean(1), [0.025 / 3, 1 - 0.025 / 3]).tolist()
        for k, d in effects.items()
    }
    out = dict(
        threshold=threshold,
        auc=float(roc_auc_score(np.tile([1, 0], 56), test[:, :, ::2, 0].flatten())),
        counts=act.sum((0, 1)).tolist(),
        intervals=ci,
        passed=min(x[0] for x in ci.values()) > 0,
    )
    csv = "method,valid_logp,easy_logp,hard_logp,primary_mean,valid_hits,easy_hits,hard_hits\n"
    for name, z in zip(["base", "self", "gate"], [b, v, y]):
        lp = z[..., :3]
        csv += (
            ",".join(
                map(
                    str,
                    [
                        name,
                        *lp.mean((0, 1, 3)),
                        lp[:, :, ::2].mean(),
                        *z[..., 3].sum((0, 1)).astype(int),
                    ],
                )
            )
            + "\n"
        )
    if "--save" in sys.argv:
        Path("results.csv").write_text(csv)
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert (
        json.loads(Path("summary.json").read_text()) == out
        and Path("results.csv").read_text() == csv
    )
    print(out, csv)


if __name__ == "__main__":
    main()
