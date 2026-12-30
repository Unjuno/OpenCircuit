import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score


def gate(shown):
    threshold = float(np.median(shown[:4]))
    return threshold, shown[4:] > threshold


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../85/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1).reshape(12, 8, 2, 9)
    assert np.isfinite(a).all() and np.isin(a[..., [4, 8]], [0, 1]).all()
    threshold, act = gate(a[..., 0])
    test = a[4:]
    b = test[..., 1:5]
    v = test[..., 5:9]
    y = np.where(act[..., None], v, b)
    idx = np.random.default_rng(9701).integers(8, size=(20000, 8))
    effects = dict(
        base=(y - b)[..., :3].mean((1, 2, 3)),
        self=(y - v)[..., :3].mean((1, 2, 3)),
        rate=act[:, :, 0].mean(1) - act[:, :, 1].mean(1),
    )
    ci = {
        k: np.quantile(d[idx].mean(1), [0.025 / 3, 1 - 0.025 / 3]).tolist()
        for k, d in effects.items()
    }
    out = dict(
        threshold=threshold,
        auc=float(roc_auc_score(np.tile([1, 0], 64), test[..., 0].flatten())),
        counts=act.sum((0, 1)).tolist(),
        intervals=ci,
        passed=min(x[0] for x in ci.values()) > 0,
    )
    csv = "method,valid_logp,misled_logp,mean_logp,valid_hits,misled_hits\n"
    for name, z in zip(["base", "self", "gate"], [b, v, y]):
        lp = z[..., :3]
        csv += (
            ",".join(
                map(
                    str,
                    [
                        name,
                        *lp.mean((0, 1, 3)),
                        lp.mean(),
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
