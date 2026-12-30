import numpy as np
from pathlib import Path
import json, sys

cfg = json.loads(Path("config.yaml").read_text())
names = ["base", "instruct", "mix", *map(str, cfg["bank"])]


def load(split):
    env = json.loads(Path(split + "_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt(split + ".csv", delimiter=",", skiprows=1)
    assert a.shape == (180, len(names)) and np.isfinite(a).all()
    x = a.reshape(36, 5, -1)
    return x[:, 0] - x[:, 1:].max(1)


def choose(d):
    return max(
        [1, *range(3, len(names))], key=lambda j: ((d[:, j] > 0).sum(), d[:, j].mean())
    )


def main():
    d = load("dev")
    j = choose(d)
    choice = json.dumps({"index": j, "name": names[j]})
    f = Path("choice.json")
    if "--lock" in sys.argv:
        with f.open("x") as w:
            w.write(choice)
        print(choice)
        return
    assert f.read_text() == choice
    t = load("test")
    h = (t > 0).astype(int)
    rows = ["method,dev_hits,test_hits,dev_margin,test_margin"]
    for i, name in enumerate(names):
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        (d[:, i] > 0).sum(),
                        h[:, i].sum(),
                        d[:, i].mean(),
                        t[:, i].mean(),
                    ],
                )
            )
        )
    draws = np.random.default_rng(cfg["seed"]).integers(12, size=(20000, 12))
    ci = {}
    for k in range(3):
        delta = (h[:, j] - h[:, k]).reshape(12, 3).mean(1)
        ci[names[k]] = [
            delta.mean(),
            *np.quantile(delta[draws].mean(1), [0.025 / 3, 1 - 0.025 / 3]),
        ]
    missed = ~h[:, :3].any(1)
    novel = int(h[missed, j].sum())
    report = dict(
        selected=names[j],
        mean_lo_hi=ci,
        joint_miss=int(missed.sum()),
        novel=novel,
        oracle_new=int(h[missed, 3:].any(1).sum()),
        passes=bool(novel and all(v[1] > 0 for v in ci.values())),
    )
    for f, s in {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(report, indent=2) + "\n",
    }.items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
        print(s)


if __name__ == "__main__":
    main()
