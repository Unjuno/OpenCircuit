import json, sys
from pathlib import Path
from pools import groups, fit, np


def report():
    x = np.loadtxt("train.csv", delimiter=",", skiprows=1)
    env = json.loads(Path("train_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../183/train_environment.json").read_text())["frozen"]
    )
    assert x.shape == (192, 79) and np.isfinite(x).all()
    old = np.loadtxt("../183/train.csv", delimiter=",", skiprows=1)
    z = x[:, :72].reshape(192, 12, 6)
    np.testing.assert_allclose(
        z[:, [0, 1, 4, 9]],
        old[:, :36].reshape(192, 6, 6)[:, [0, 1, 5, 3]],
        rtol=0,
        atol=1e-8,
    )
    np.testing.assert_array_equal(x[:, 72:], old[:, 36:])
    p = np.exp(-z[:, :, :3].transpose(0, 2, 1).reshape(-1, 12))
    lock = {}
    loss = {}
    rows = ["method,nll,ppl"]
    for name, index in groups.items():
        w = fit(p[:, index])
        np.testing.assert_allclose(w.sum(), 1)
        lock[name] = w.tolist()
        m = -np.log(p[:, index] @ w).mean()
        loss[name] = m
        rows.append(f"{name},{m},{np.exp(m)}")
    out = dict(
        passes=bool(loss["positive"] < min(loss["negative"], loss["intact"])),
        dense_TFLOP=2
        * (
            192 * (9 * 106168320 + 3 * 576 * 49152)
            + 18 * (x[:, -1].sum() * 1179648 + 192 * 6438912)
        )
        / 1e12,
    )
    return {
        "lock.json": json.dumps(lock, indent=2) + "\n",
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
