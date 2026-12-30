import sys, json
from pathlib import Path
import numpy as np


def report():
    cfg = json.loads(Path("config.yaml").read_text())
    env = json.loads(Path("test_environment.json").read_text())
    expected = [
        json.loads(Path(f"../{d}/environment.json").read_text())["frozen"][0]
        for d in [27, 70]
    ]
    assert env["updated"] == 0 and env["frozen"] == expected
    raw = np.loadtxt("test.csv", delimiter=",", skiprows=1)
    assert raw.shape == (192, 55) and np.isfinite(raw).all()
    z = raw[:, :48].reshape(192, 8, 6)
    np.testing.assert_allclose(
        z[:, 2, :3], -np.log(np.exp(-z[:, :2, :3]).mean(1)), rtol=0, atol=1e-8
    )
    assert np.isin(z[:, :, 3:], [0, 1]).all()
    valid = raw[:, 48:51].astype(bool)
    mass = raw[:, 51:54]
    assert np.all((mass >= 0) & (mass <= 1)) and not mass[~valid].any()
    for k in range(1, 8):
        np.testing.assert_allclose(z[:, k, :3][~valid], z[:, 0, :3][~valid], atol=1e-8)
    loss = z[:, :, :3].mean(2)
    h = z[:, :, 3:].prod(2)
    out = dict(
        valid=int(valid.sum()),
        shared=env["shared"],
        mean_mass=mass[valid].mean(),
        novel=int(h[~h[:, :7].any(1), 7].sum()),
        dense_TFLOP=2
        * (
            192 * (9 * 106168320 + 3 * 576 * 49152)
            + 18 * (raw[:, -1].sum() * 1179648 + 192 * 6438912)
        )
        / 1e12,
    )
    names = [
        "base",
        "projected",
        "mean",
        "intact",
        "negative",
        "old",
        "head18",
        "positive",
    ]
    rows = ["method,em,nll,ppl,positive_rescue,positive_harm"]
    for i, name in enumerate(names):
        d = h[:, 7] - h[:, i]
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
    passes = True
    for label, y in [("em", h), ("nll_gain", -loss)]:
        passes = label == "nll_gain" or out["novel"] > 0
        out[label] = {}
        for i, name in enumerate(names[:-1]):
            d = (y[:, 7] - y[:, i]).reshape(16, 12).mean(1)
            ci = np.quantile(d[draws].mean(1), [0.025 / 7, 1 - 0.025 / 7])
            passes = passes and ci[0] > 0
            out[label][name] = [d.mean(), *ci]
        out[label + "_passes"] = bool(passes)
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
