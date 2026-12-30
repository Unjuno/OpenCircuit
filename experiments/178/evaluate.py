import sys, json
from pathlib import Path
import numpy as np


def ceiling(hit):
    controls = hit[:, :3]
    positive = hit[:, 3::3]
    others = np.concatenate([controls, hit[:, 4::3], hit[:, 5::3]], axis=1)

    def item(h):
        return h.all(2).any(1)

    def token(h):
        return h.any(1).all(1)

    available = np.concatenate([controls, positive], axis=1)
    return dict(
        intact=int(item(controls).sum()),
        expanded=int(item(available).sum()),
        new=int((item(positive) & ~item(controls)).sum()),
        beyond_controls=int((item(positive) & ~item(others)).sum()),
        intact_token=int(token(controls).sum()),
        expanded_token=int(token(available).sum()),
    )


def report():
    cfg = json.loads(Path("config.yaml").read_text())
    env = json.loads(Path("train_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    data = np.loadtxt("train.csv", delimiter=",", skiprows=1)
    assert data.shape == (192, 108) and np.isfinite(data).all()
    z = data.reshape(192, 18, 6)
    loss = z[:, :, :3]
    assert (loss >= 0).all() and np.isin(z[:, :, 3:], [0, 1]).all()
    np.testing.assert_allclose(
        loss[:, 2], -np.log(np.exp(-loss[:, :2]).mean(1)), rtol=0, atol=1e-8
    )
    hit = z[:, :, 3:].astype(bool)
    em = hit.all(2)
    out = ceiling(hit)
    prior = np.loadtxt("../177/train.csv", delimiter=",", skiprows=1).reshape(z.shape)
    np.testing.assert_allclose(z[:, :3], prior[:, :3], rtol=0, atol=1e-8)
    prev = prior[:, 3::3, 3:].all(2).any(1)
    out["shared_new"] = int(
        (prev & hit[:, 3::3].all(2).any(1) & ~hit[:, :3].all(2).any(1)).sum()
    )
    out["passes"] = out["new"] > 0
    names = Path("train.csv").read_text().splitlines()[0].split(",")[::6]
    draws = np.random.default_rng(cfg["seed"]).integers(16, size=(20000, 16))
    rows = ["method,em,rescue_base,harm_base,new,nll,ppl,gain_vs_mean,lo,hi"]
    for j, key in enumerate(names):
        d = (loss[:, 2] - loss[:, j]).reshape(16, -1).mean(1)
        ci = np.quantile(d[draws].mean(1), [0.025, 0.975])
        m = loss[:, j].mean()
        h = em[:, j]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        key.split("_")[0],
                        h.sum(),
                        (h & ~em[:, 0]).sum(),
                        (~h & em[:, 0]).sum(),
                        (h & ~em[:, :3].any(1)).sum(),
                        m,
                        np.exp(m),
                        d.mean(),
                        *ci,
                    ],
                )
            )
        )
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
