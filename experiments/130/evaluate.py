from pathlib import Path
import json, sys, numpy as np


def flags(x):
    scores = np.concatenate([x[:, :, :4], 2 * x[:, :, 1:2] - x[:, :, 4:5]], axis=2)
    return (scores[:, 0] > scores[:, 1:].max(1)).astype(int)


def report():
    names = ["base", "instruct", "mix", "positive2", "reflected20"]
    rows = ["cohort,method,hits,novel,rescued_vs_base,harmed_vs_base"]
    groups = []
    for split in ["dev", "test"]:
        env = json.loads(Path(split + "_environment.json").read_text())
        assert (
            env["updated"] == 0
            and env["frozen"]
            == json.loads(Path("../27/environment.json").read_text())["frozen"]
        )
        x = np.loadtxt(split + ".csv", delimiter=",", skiprows=1)
        assert x.shape == (180, 5) and np.isfinite(x).all()
        h = flags(x.reshape(36, 5, 5))
        groups.append(h)
        for i, name in enumerate(names):
            d = h[:, i] - h[:, 0]
            rows.append(
                ",".join(
                    map(
                        str,
                        [
                            split,
                            name,
                            h[:, i].sum(),
                            h[~h[:, :3].any(1), i].sum(),
                            (d > 0).sum(),
                            (d < 0).sum(),
                        ],
                    )
                )
            )
    h = np.vstack(groups)
    draws = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(24, size=(20000, 24))
    out = {}
    for j in [3, 4]:
        ci = {}
        for k in range(3):
            d = (h[:, j] - h[:, k]).reshape(24, 3).mean(1)
            ci[names[k]] = [
                d.mean(),
                *np.quantile(d[draws].mean(1), [0.025 / 6, 1 - 0.025 / 6]),
            ]
        replicated = all(a[~a[:, :3].any(1), j].any() for a in groups)
        out[names[j]] = dict(
            mean_lo_hi=ci,
            replicated=replicated,
            passes=replicated and all(v[1] > 0 for v in ci.values()),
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
