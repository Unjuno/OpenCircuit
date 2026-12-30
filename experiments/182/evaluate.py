import json, sys
from pathlib import Path
import numpy as np


def statistics(x):
    return dict(
        mean=x.mean(),
        median=np.median(x),
        std=x.std(ddof=1),
        minimum=x.min(),
        maximum=x.max(),
    )


def report():
    cfg = json.loads(Path("config.yaml").read_text())
    env = json.loads(Path("train_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    z = np.loadtxt("train.csv", delimiter=",", skiprows=1).reshape(192, 15, 6)
    assert np.isfinite(z).all() and np.isin(z[:, :, 3:], [0, 1]).all()
    old = np.loadtxt("../178/train.csv", delimiter=",", skiprows=1).reshape(192, 18, 6)
    np.testing.assert_allclose(z[:, :5], old[:, :5], rtol=0, atol=1e-8)
    loss = z[:, :, :3].mean(2)
    hits = z[:, :, 3:].prod(2)
    names = [
        "base",
        "instruct",
        "mean",
        "direct",
        "reflection",
        *[f"random{k}" for k in cfg["seeds"]],
    ]
    rows = ["method,em,rescue,harm,new,nll,ppl"]
    intact = hits[:, :4].any(1)
    for i, name in enumerate(names):
        h = hits[:, i]
        d = h - hits[:, 0]
        m = loss[:, i].mean()
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        int(h.sum()),
                        (d > 0).sum(),
                        (d < 0).sum(),
                        int(h[~intact].sum()),
                        m,
                        np.exp(m),
                    ],
                )
            )
        )
    out = dict(
        new=int(hits[~intact, 4].sum()),
        unique=int(hits[~np.delete(hits, 4, 1).any(1), 4].sum()),
    )
    draws = np.random.default_rng(cfg["seed"]).integers(16, size=(20000, 16))
    passes = out["new"] > 0
    for label, y in [("em", hits), ("nll_gain", -loss)]:
        out[label] = {}
        for i, name in enumerate(names[:4] + ["permutations"]):
            control = y[:, i] if i < 4 else y[:, 5:].mean(1)
            d = (y[:, 4] - control).reshape(16, 12).mean(1)
            ci = np.quantile(d[draws].mean(1), [0.0025, 0.9975])
            out[label][name] = [d.mean(), *ci]
            passes = passes and (ci[0] > 0 if label == "em" else ci[0] >= 0)
        v = y[:, 5:].mean(0)
        out[label]["permutation_scores"] = statistics(v)
        out[label]["fraction_beaten"] = float((v < y[:, 4].mean()).mean())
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
