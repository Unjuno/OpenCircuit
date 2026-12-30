import json, sys
from pathlib import Path
import numpy as np
from dates import conditions, dates


def report():
    cfg = json.loads(Path("config.yaml").read_text())
    env = json.loads(Path("train_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    )
    raw = np.loadtxt("train.csv", delimiter=",", skiprows=1)
    old = np.loadtxt("../190/train.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(raw[::6], old, atol=1e-8, rtol=0)
    z = raw.reshape(120, 6, 13, 9)
    assert np.isfinite(z).all() and np.isin(z[:, :, :, 3:6], [0, 1]).all()
    np.testing.assert_allclose(
        z[:, :, 2, :3], -np.log(np.exp(-z[:, :, :2, :3]).mean(2)), atol=1e-8, rtol=0
    )
    hit = z[:, :, :, 3:6]
    em = hit.all(3)
    table = json.loads(Path("numbers.json").read_text())
    prompts = [p.splitlines() for p, _ in dates(cfg["seed"])]
    month = np.array([table[p[-1][:2]] for p in prompts]).reshape(120, 6, 1)
    examples = np.array(
        [[table[line.split("=> ")[1][:2]] for line in p[:-1]] for p in prompts]
    ).reshape(120, 6, 1, 4)
    first = z[:, :, :, 6]
    copy = (first == month).sum(0)
    demo = (first[:, :, :, None] == examples).any(3).sum(0)
    names = [
        "base",
        "donor",
        "mean",
        *[f"{s}{h}" for s in ["positive", "negative"] for h in cfg["bank"]],
    ]
    rows = ["support,order,path,first,slash,last,em,source_month,demo_first,nll"]
    out = {}
    for k, (support, order) in enumerate(conditions):
        h = em[:, k]
        intact = h[:, :3].any(1)
        pos = h[:, 3:8].any(1)
        neg = h[:, 8:].any(1)
        new = int((pos & ~intact).sum())
        unique = int((pos & ~intact & ~neg).sum())
        out[support + "_" + order] = dict(
            intact=int(intact.sum()),
            new=new,
            unique=unique,
            passes=bool(order == "swap" and new >= 3 and unique >= 1),
        )
        for j, name in enumerate(names):
            rows.append(
                ",".join(
                    map(
                        str,
                        [
                            support,
                            order,
                            name,
                            *hit[:, k, j].sum(0).astype(int),
                            h[:, j].sum(),
                            copy[k, j],
                            demo[k, j],
                            z[:, k, j, :3].mean(),
                        ],
                    )
                )
            )
    draws = np.random.default_rng(19101).integers(120, size=(20000, 120))
    for label, i, j in [("support", 2, 0), ("visibility", 4, 2), ("order", 3, 2)]:
        d = em[:, i, 0].astype(float) - em[:, j, 0]
        out[label] = [
            d.mean(),
            *np.quantile(d[draws].mean(1), [0.025 / 3, 1 - 0.025 / 3]),
        ]
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
