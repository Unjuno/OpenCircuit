import json, sys
from pathlib import Path
import numpy as np


def assess(a):
    assert a.shape == (108, 14) and np.isfinite(a).all()
    assert np.isin(a[:, :13], [0, 1]).all()
    assert (a[2::3, 13] >= a[1::3, 13]).all()
    active = a[:, 13].astype("f") > np.float32(
        json.loads(Path("../97/summary.json").read_text())["threshold"]
    )

    def add(x):
        return (
            np.column_stack(
                [
                    x,
                    np.where(active, x[:, 1], x[:, 0]),
                    np.where(active, x[:, 4], x[:, 3]),
                ]
            )
            .reshape(36, 3, 7)
            .astype(bool)
        )

    hit, copy = add(a[:, :5]), add(a[:, 5:10])
    assert np.array_equal(hit[:, 0], copy[:, 0])
    assert not (hit[:, 1:] & copy[:, 1:]).any()
    assert (np.diff(a[:, 10:13], axis=1) <= 0).all()
    assert np.array_equal(hit[:, :, 6].flatten(), a[:, 12])
    names = "base instruct mix self transfer switch response".split()
    true = hit[:, 0].astype(int) + hit[:, 2]
    u = true - copy[:, 2]
    lines = ["method,valid,first_hit,selected_hit,first_copy,selected_copy,utility"]
    for i, name in enumerate(names):
        lines.append(
            ",".join(
                map(
                    str,
                    [name, *hit[:, :, i].sum(0), *copy[:, 1:, i].sum(0), u[:, i].sum()],
                )
            )
        )
    idx = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(12, size=(20000, 12))
    ci = {}
    for j in [5, 0, 1, 2, 3]:
        d = (u[:, 6] - u[:, j]).reshape(12, 3).mean(1)
        ci[names[j]] = [d.mean(), *np.quantile(d[idx].mean(1), [0.005, 0.995])]
    result = dict(
        response_minus_control_mean_lo_hi=ci,
        passes=bool(
            all(v[1] > 0 for v in ci.values()) and true[:, 6].sum() > true[:, 5].sum()
        ),
        novel=int((hit[:, ::2, 6] & ~hit[:, ::2, :2].any(2)).sum()),
        active=active.reshape(-1, 3).sum(0).tolist(),
    )
    return {
        "results.csv": "\n".join(lines) + "\n",
        "summary.json": json.dumps(result, indent=2) + "\n",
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
