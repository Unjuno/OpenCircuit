from pathlib import Path
import json, sys
import numpy as np


def assess(a):
    assert a.shape == (72, 12) and np.isfinite(a).all()
    assert np.isin(a[:, :10], [0, 1]).all()
    assert np.allclose(a[::2, 10:], a[1::2, 10:][:, ::-1])
    choose = (a[:, 10] >= a[:, 11]) == (np.arange(72) % 2 == 0)
    hit = np.column_stack([a[:, :5], choose]).astype(int)
    wrong = np.column_stack([a[:, 5:10], ~choose]).astype(int)
    assert (hit + wrong <= 1).all()
    names = "base instruct mix self transfer score_copy".split()
    lines = ["method,true_first,true_last,wrong,neither"]
    for i, name in enumerate(names):
        lines.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        hit[::2, i].sum(),
                        hit[1::2, i].sum(),
                        wrong[:, i].sum(),
                        (1 - hit[:, i] - wrong[:, i]).sum(),
                    ],
                )
            )
        )
    controls = [0, 1, 2, 5]
    idx = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(12, size=(20000, 12))
    ci = {}
    for i in controls:
        d = (hit[:, 4] - hit[:, i]).reshape(12, 6).mean(1)
        ci[names[i]] = [d.mean(), *np.quantile(d[idx].mean(1), [0.00625, 0.99375])]
    novel = int((hit[:, 4].astype(bool) & ~hit[:, controls].any(1)).sum())
    return {
        "results.csv": "\n".join(lines) + "\n",
        "summary.json": json.dumps(
            dict(
                mean_lo_hi=ci,
                novel=novel,
                passes=bool(novel and all(x[1] > 0 for x in ci.values())),
            ),
            indent=2,
        )
        + "\n",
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
