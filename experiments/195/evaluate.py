import json, sys
from pathlib import Path
import numpy as np


def report():
    env = json.loads(Path("test_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    )
    z = np.loadtxt("test.csv", delimiter=",", skiprows=1).reshape(288, 8, 7)
    assert np.isfinite(z).all() and np.isin(z[:, :, 3:], [0, 1]).all()
    np.testing.assert_allclose(
        z[:, 2, :3], -np.log(np.exp(-z[:, :2, :3]).mean(1)), atol=1e-8, rtol=0
    )
    for j in range(3, 8):
        np.testing.assert_array_equal(z[:, j, 3:5], z[:, int(j >= 6), 3:5])
    names = ["donor", "base", "mean", "mask5", "mask6", "mask7", "positive", "reverse"]
    h = z[:, :, 3:6].prod(2)
    rows = ["path,day,slash,month,copied,em,nll,ppl"]
    for i, name in enumerate(names):
        m = z[:, i, :3].mean()
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        *z[:, i, 3:].sum(0).astype(int),
                        int(h[:, i].sum()),
                        m,
                        np.exp(m),
                    ],
                )
            )
        )
    draws = np.random.default_rng(19501).integers(72, size=(20000, 72))
    out = {}
    for target, controls in [(4, [0, 1, 2, 3, 5]), (7, [0, 1, 2, 4, 6])]:
        novel = int(h[~h[:, controls].any(1), target].sum())
        ci = {}
        passes = novel > 0
        for i in controls:
            d = h[:, target] - h[:, i]
            diff = d.reshape(72, 4).mean(1)
            bounds = np.quantile(diff[draws].mean(1), [0.0025, 0.9975])
            ci[names[i]] = dict(
                rescue=int((d > 0).sum()),
                harm=int((d < 0).sum()),
                gain=diff.mean(),
                interval=bounds.tolist(),
            )
            passes = passes and bounds[0] > 0
        out[names[target]] = dict(novel=novel, contrasts=ci, passes=bool(passes))
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
