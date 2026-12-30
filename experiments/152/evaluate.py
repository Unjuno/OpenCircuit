from pathlib import Path
import json, sys, numpy as np


def choose(x):
    top = x.argmax(1)
    gaps = np.diff(np.sort(x, axis=1)[:, -2:], axis=1)[:, 0]
    offered = np.where(top[:, 4:9] != top[:, 2, None], gaps[:, 4:9], -np.inf)
    return np.where(offered.max(1) > gaps[:, 2], 4 + offered.argmax(1), 2)


def report():
    env = json.loads(Path("test_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("../150/test.csv", delimiter=",", skiprows=1)[:, :60].reshape(
        192, 10, 6
    )
    x = np.loadtxt("test.csv", delimiter=",", skiprows=1).reshape(192, 5, 10)
    err = abs(x[:, 0] + a[:, :, 3:].mean(2)).max()
    assert err < 1e-4 and np.isfinite(x).all()
    assert (np.diff(np.sort(x, axis=1)[:, -2:], axis=1) > 0).all()
    h = (x[:, 0] > x[:, 1:].max(1)).astype(int)
    j = choose(x)
    y = h[np.arange(len(j)), j]
    delta = h[:, 9] - h[:, 2]
    free = a[:, 9, 2] - a[:, 2, 2]
    draws = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(16, size=(20000, 16))
    ci = {}
    for name, d in dict(
        format_interaction=delta - free,
        sequence_minus_token=y - h[:, 9],
        sequence_minus_70=y - h[:, 2],
    ).items():
        b = d.reshape(16, 12).mean(1)
        ci[name] = [
            b.mean(),
            *np.quantile(b[draws].mean(1), [0.025 / 3, 1 - 0.025 / 3]),
        ]
    rows = ["method,hits,novel,rescue,harm"]
    names = (
        ["14M", "31M", "70M", "mix"]
        + [f"layer{i}" for i in range(5)]
        + ["token", "sequence"]
    )
    missed = ~h[:, :4].any(1)
    for name, v in zip(names, np.column_stack([h, y]).T):
        d = v - h[:, 2]
        rows.append(
            ",".join(
                map(str, [name, v.sum(), v[missed].sum(), (d > 0).sum(), (d < 0).sum()])
            )
        )
    out = dict(
        max_abs_replay_error=err,
        mean_lo_hi=ci,
        passes=all(z[1] > 1e-12 for z in ci.values()),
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
        print(s)
