import sys, json
from pathlib import Path
import numpy as np


def report():
    cfg = json.loads(Path("config.yaml").read_text())
    env = json.loads(Path("train_environment.json").read_text())
    expected = [
        json.loads(Path(f"../{d}/environment.json").read_text())["frozen"][0]
        for d in [27, 70]
    ]
    assert env["updated"] == 0 and env["frozen"] == expected
    raw = np.loadtxt("train.csv", delimiter=",", skiprows=1)
    assert raw.shape == (192, 43) and np.isfinite(raw).all()
    z = raw[:, :36].reshape(192, 6, 6)
    old = np.loadtxt("../177/train.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(z[:, 0], old[:, :6], rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        z[:, 2, :3], -np.log(np.exp(-z[:, :2, :3]).mean(1)), rtol=0, atol=1e-8
    )
    assert np.isin(z[:, :, 3:], [0, 1]).all()
    valid = raw[:, 36:39].astype(bool)
    mass = raw[:, 39:42]
    assert np.all((mass >= 0) & (mass <= 1)) and not mass[~valid].any()
    for k in range(1, 6):
        np.testing.assert_allclose(z[:, k, :3][~valid], z[:, 0, :3][~valid], atol=1e-8)
    loss = z[:, :, :3].mean(2)
    h = z[:, :, 3:].prod(2)
    out = dict(
        valid=int(valid.sum()),
        shared=env["shared"],
        mean_mass=mass[valid].mean(),
        novel=int(h[~h[:, :5].any(1), 5].sum()),
        dense_TFLOP=2
        * (
            192 * (9 * 106168320 + 3 * 576 * 49152)
            + 9 * (raw[:, 42].sum() * 1179648 + 192 * 6438912)
        )
        / 1e12,
    )
    names = ["base", "projected", "mean", "reverse", "adjacent", "head13"]
    rows = ["method,em,nll,ppl,head13_rescue,head13_harm"]
    for i, name in enumerate(names):
        d = h[:, 5] - h[:, i]
        m = loss[:, i].mean()
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        int(h[:, i].sum()),
                        m,
                        np.exp(m),
                        (d > 0).sum(),
                        (d < 0).sum(),
                    ],
                )
            )
        )
    draws = np.random.default_rng(cfg["seed"]).integers(16, size=(20000, 16))
    passes = out["novel"] > 0
    for label, y in [("em", h), ("nll_gain", -loss)]:
        out[label] = {}
        for i, name in enumerate(names[:-1]):
            d = (y[:, 5] - y[:, i]).reshape(16, 12).mean(1)
            ci = np.quantile(d[draws].mean(1), [0.0025, 0.9975])
            passes = passes and ci[0] > 0
            out[label][name] = [d.mean(), *ci]
    out["passes"] = bool(passes)
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
