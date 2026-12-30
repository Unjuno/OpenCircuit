import numpy as np
import json, sys
from pathlib import Path


def margins(x):
    i = 1 + x[:, 1:, 0].argmax(1)
    return x[:, 0] - x[np.arange(len(x)), i]


def assess(x, rank=margins):
    assert x.shape == (180, 5) and np.isfinite(x).all() and (x <= 0).all()
    x = x.reshape(36, 5, 5)
    d = rank(x)
    h = (d > 0).astype(int)
    first = x[:, 0] > x[:, 1]
    names = "base instruct mix self transfer".split()
    rows = ["method,correct,first_correct,mean_margin,rescue_vs_mix,harm_vs_mix"]
    for j, name in enumerate(names):
        delta = h[:, j] - h[:, 2]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        h[:, j].sum(),
                        first[:, j].sum(),
                        d[:, j].mean(),
                        (delta > 0).sum(),
                        (delta < 0).sum(),
                    ],
                )
            )
        )
    draws = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(12, size=(20000, 12))
    ci = {}
    for j in range(3):
        a = (h[:, 4] - h[:, j]).reshape(12, 3).mean(1)
        ci[names[j]] = [
            a.mean(),
            *np.quantile(a[draws].mean(1), [0.025 / 3, 1 - 0.025 / 3]),
        ]
    missed = ~h[:, :3].any(1)
    novel = int(h[missed, 4].sum())
    report = dict(
        mean_lo_hi=ci,
        joint_miss=int(missed.sum()),
        novel=novel,
        passes=bool(novel and all(v[1] > 0 for v in ci.values())),
    )
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(report, indent=2) + "\n",
    }


if __name__ == "__main__":
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    for f, s in assess(np.loadtxt("audit.csv", delimiter=",", skiprows=1)).items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
        print(s)
