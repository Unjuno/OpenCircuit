import json
from pathlib import Path
import numpy as np


def load(split):
    env = json.loads(Path(split + "_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    n = 288 if split == "test" else 192
    x = np.loadtxt(split + ".csv", delimiter=",", skiprows=1)
    assert x.shape == (n, 63) and np.isfinite(x).all()
    if split == "train":
        old = np.loadtxt("../177/train.csv", delimiter=",", skiprows=1).reshape(
            n, 18, 6
        )
        np.testing.assert_allclose(
            x[:, :30], old[:, [0, 1, 2, 9, 10]].reshape(n, 30), rtol=0, atol=1e-8
        )
    x = x.reshape(n, 21, 3).transpose(0, 2, 1).reshape(-1, 21)
    assert np.isin(x[:, [1, 3, 5, 7, 9, 10]], [0, 1]).all()
    assert (abs(x[:, 7] - x[:, 1]) <= x[:, 10]).all()
    return x


def gate(diff, f, lock):
    return (diff == 1) & (f @ lock["coef"] + lock["bias"] > 0)


def policies(x, lock):
    take = gate(x[:, 10], x[:, 11:], lock)
    y = np.where(take[:, None], x[:, 6:8], x[:, :2])
    a = np.column_stack([x[:, :10], y]).reshape(-1, 3, 6, 2)
    return a[:, :, :, 0].mean(1), a[:, :, :, 1].prod(1), take


def fit():
    train = load("train")
    cal, val = np.split(load("calval"), 2)
    t = train[train[:, 10] == 1]
    f = t[:, 11:]
    y = t[:, 7] - t[:, 1]
    scale = f.std(0).clip(1e-8)
    z = (f - f.mean(0)) / scale
    coef = np.linalg.solve(z.T @ z + 20 * np.eye(10), z.T @ (y - y.mean())) / scale
    c = cal[cal[:, 10] == 1]
    assert len(c)
    bias = (c[:, 7] - c[:, 1] - c[:, 11:] @ coef).mean()
    lock = dict(
        coef=coef.tolist(),
        bias=bias,
        train_disagreements=len(t),
        cal_disagreements=len(c),
    )
    loss, hit, _ = policies(val, lock)
    scores = {
        k: [int(hit[:, i].sum()), loss[:, i].mean()]
        for k, i in zip(["never", "gate", "always"], [0, 5, 3])
    }
    lock.update(
        validation=scores,
        selected=min(scores, key=lambda k: (-scores[k][0], scores[k][1])),
    )
    return lock


if __name__ == "__main__":
    lock = fit()
    Path("lock.json").write_text(json.dumps(lock, indent=2))
    print(lock)
