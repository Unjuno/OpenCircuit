import json, sys, time, resource
import numpy as np
from pathlib import Path

sys.path.insert(1, "../239")


from evaluate239 import outcomes


def folds():
    cfg = json.loads(Path("config.yaml").read_text())
    i, j = np.indices((10, 32)).reshape(2, -1)
    for u in range(cfg["block_folds"]):
        for v in range(cfg["operand_folds"]):
            b = i % cfg["block_folds"] == u
            o = j % cfg["operand_folds"] == v
            yield ~b & ~o, b & o


def ridge(x, y, z, alpha):
    mu = x.mean(0)
    sd = x.std(0).clip(1e-8)
    a = (x - mu) / sd
    w = np.linalg.solve(a.T @ a + alpha * np.eye(a.shape[1]), a.T @ (y - y.mean()))
    return (z - mu) / sd @ w + y.mean()


def predict():
    alpha = json.loads(Path("config.yaml").read_text())["alpha"]
    x = np.loadtxt("../239/screen.csv", delimiter=",")
    h = outcomes(x).reshape(-1, 2)
    d = h[:, 1].astype(int) - h[:, 0]
    # Load generators with the original relative paths.
    from addition import crossed

    digits = np.array(
        [
            [int(ch) for ch in q.splitlines()[-1] if ch.isdigit()]
            for q, y, c in crossed()
        ]
    )
    pred = np.full((len(x), 3), np.nan)
    for train, test in folds():
        for i, f in enumerate([x[:, 8:], x[:, 8:10], digits]):
            pred[test, i] = ridge(f[train], d[train], f[test], alpha)
    assert np.isfinite(pred).all()
    return pred


if __name__ == "__main__":
    start = time.monotonic()
    np.savetxt("scores.csv", predict(), delimiter=",")
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                neural_forwards=0,
                donor_updates=0,
            ),
            indent=2,
        )
    )
