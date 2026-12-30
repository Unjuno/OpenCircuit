import json
from pathlib import Path
import numpy as np


def load(split):
    n = 288 if split == "test" else 192
    env = json.loads(Path(split + "_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"]
    )
    x = np.loadtxt(split + ".csv", delimiter=",", skiprows=1)
    assert x.shape == (n, 69) and np.isfinite(x).all()
    x = x.reshape(-1, 23)
    assert np.isin(x[:, 7:14], [0, 1]).all()
    for k, w in enumerate(
        [[1 / 3] * 3, json.loads(Path("../154/choice.json").read_text())[0]], 3
    ):
        np.testing.assert_allclose(
            x[:, k], -np.log(np.exp(-x[:, :3]) @ w), atol=1e-8, rtol=0
        )
    return x


def predict(f, lock):
    return f @ lock["coef"] + lock["bias"]


def fit(train, dev):
    f = train[:, 14:]
    y = train[:, 4] - train[:, 5]
    scale = f.std(0).clip(1e-8)
    z = (f - f.mean(0)) / scale
    slope = np.linalg.solve(z.T @ z + 100 * np.eye(9), z.T @ (y - y.mean())) / scale
    lock = dict(coef=slope.tolist(), bias=y.mean() - f.mean(0) @ slope)
    cal, val = np.split(dev, 2)
    shift = np.median(cal[:, 4] - cal[:, 5] - predict(cal[:, 14:], lock))
    lock["bias"] += shift
    take = predict(val[:, 14:], lock) > 0
    losses = [
        val[:, 4].mean(),
        np.where(take, val[:, 5], val[:, 4]).mean(),
        val[:, 5].mean(),
    ]
    lock.update(
        shift=shift,
        validation=losses,
        choice=["never", "gate", "always"][np.argmin(losses)],
    )
    return lock


if __name__ == "__main__":
    lock = fit(load("train"), load("dev"))
    print(lock)
    Path("lock.json").write_text(json.dumps(lock, indent=2))
