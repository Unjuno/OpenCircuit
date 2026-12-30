import numpy as np
from pathlib import Path
import json, sys


def additive(x):
    ref = x[:, :, 1]
    return ref + (x[:, :, 3:] - ref[:, :, None]).sum(2)


def report():
    hull = np.genfromtxt(
        "../132/results.csv", names=True, delimiter=",", dtype=None, encoding="utf8"
    )
    rows = [
        "split,base,instruct,mix,additive,joint,joint_only,mean_abs_interaction,rescue_vs_add,harm_vs_add"
    ]
    hits = []
    extra = []
    for split in ["dev", "test"]:
        env = json.loads(Path(split + "_environment.json").read_text())
        assert (
            env["updated"] == 0
            and env["frozen"]
            == json.loads(Path("../27/environment.json").read_text())["frozen"]
        )
        x = np.loadtxt("../131/" + split + ".csv", delimiter=",", skiprows=1).reshape(
            36, 5, 8
        )
        y = np.loadtxt(split + ".csv", delimiter=",", skiprows=1).reshape(36, 5, 2)
        assert np.array_equal(x[:, :, 1], y[:, :, 0]) and np.isfinite(y).all()
        add = additive(x)
        joint = y[:, :, 1]
        z = np.dstack([x[:, :, :3], add, joint])
        h = (z[:, 0] > z[:, 1:].max(1)).astype(int)
        hits.append(h)
        r = hull[hull["split"] == split]
        assert np.array_equal(r["index"], np.arange(36))
        new = int(((r["expanded"] < 0) & (h[:, 3] == 0) & (h[:, 4] == 1)).sum())
        extra.append(new)
        d = h[:, 4] - h[:, 3]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        split,
                        *h.sum(0),
                        new,
                        abs(joint - add).mean(),
                        (d > 0).sum(),
                        (d < 0).sum(),
                    ],
                )
            )
        )
    h = np.vstack(hits)
    draws = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(24, size=(20000, 24))
    ci = {}
    for k, name in enumerate(["base", "instruct", "mix", "additive"]):
        a = (h[:, 4] - h[:, k]).reshape(24, 3).mean(1)
        ci[name] = [a.mean(), *np.quantile(a[draws].mean(1), [0.00625, 0.99375])]
    out = dict(
        mean_lo_hi=ci,
        passes=bool(min(extra) > 0 and all(v[1] > 0 for v in ci.values())),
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
