import sys, json
from pathlib import Path
import numpy as np


def report():
    cfg = json.loads(Path("config.yaml").read_text())
    env = json.loads(Path("test_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    old = np.loadtxt("../178/train.csv", delimiter=",", skiprows=1).reshape(192, 18, 6)
    assert old[:, 4::3, :3].mean((0, 2)).argmin() == 0 and cfg["bank"] == [2]
    assert not set(cfg["train"]) & set(cfg["calval"])
    z = np.loadtxt("test.csv", delimiter=",", skiprows=1).reshape(192, 9, 6)
    assert np.isfinite(z).all() and np.isin(z[:, :, 3:], [0, 1]).all()
    np.testing.assert_allclose(
        z[:, 2, :3], -np.log(np.exp(-z[:, :2, :3]).mean(1)), rtol=0, atol=1e-8
    )
    assert (z[:, 5:, 3:] == z[:, :1, 3:]).all()
    loss = z[:, :, :3].mean(2)
    h = z[:, :, 3:].all(2)
    draws = np.random.default_rng(cfg["seed"]).integers(16, size=(20000, 16))
    names = [
        "base",
        "instruct",
        "mean",
        "direct",
        "reverse",
        *[f"T{t}" for t in cfg["temperatures"]],
    ]
    rows = ["method,nll,ppl,em,reverse_rescue,reverse_harm,gain,lo,hi"]
    passes = True
    for i, m in enumerate(names):
        d = (loss[:, i] - loss[:, 4]).reshape(16, 12).mean(1)
        ci = np.quantile(d[draws].mean(1), [0.025 / 8, 1 - 0.025 / 8])
        if i != 4 and ci[0] <= 0:
            passes = False
        v = loss[:, i].mean()
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        m,
                        v,
                        np.exp(v),
                        h[:, i].sum(),
                        (h[:, 4] & ~h[:, i]).sum(),
                        (h[:, i] & ~h[:, 4]).sum(),
                        d.mean(),
                        *ci,
                    ],
                )
            )
        )
    novel = int((h[:, 4] & ~np.delete(h, 4, axis=1).any(1)).sum())
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(dict(passes=passes, novel=novel), indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
