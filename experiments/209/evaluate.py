import numpy as np
import json, sys
from pathlib import Path
from sklearn.metrics import roc_auc_score
from dates import tables


def balanced(h):
    g = h.reshape(-1, 4)
    return (g[:, 0] + g[:, 1:].mean(1)) / 2


def report():
    env = json.loads(Path("environment.json").read_text())
    expected = json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    assert env["updated"] == 0 and env["frozen"] == expected
    fit = json.loads(Path("fit_environment.json").read_text())
    assert fit["donor_updates"] == 0 and fit["frozen"] == expected[1]
    cfg = json.loads(Path("config.yaml").read_text())
    models = json.loads(Path("models.json").read_text())
    local = json.loads(Path("../206/summary.json").read_text())[0]
    x = np.loadtxt("paired.csv", delimiter=",")
    assert x.shape == (1280, 40) and np.isfinite(x).all()
    rule = np.array(
        [
            q[-8:-3] not in [l[:5] for l in q.splitlines()[:-1]]
            for group in tables(cfg)["paired"]
            for q, y in group
        ]
    )
    assert np.array_equal(rule, np.arange(len(x)) % 4 != 0)
    h = (x[:, :2] == x[:, 3:5]).all(1)[:, None] & (x[:, 2, None] == x[:, 5:7])
    probs = dict(original=x[:, 8], local=x[:, 9])
    cuts = dict(original=models[0]["threshold"], local=local["threshold"])
    for j, m in enumerate(models[1:]):
        probs[f"k{j}"] = x[:, 10 + j]
        cuts[f"k{j}"] = m["threshold"]
    gates = {k: p >= cuts[k] for k, p in probs.items()}
    np.testing.assert_array_equal(
        x[:, 7], np.where(gates["original"], x[:, 6], x[:, 5])
    )
    gates.update(intact=np.zeros(len(x), bool), parser=rule)
    rows = ["method,balanced,lookup,cross,rescue,harm,taken,cross_auc"]
    scores = {}
    for k, take in gates.items():
        y = np.where(take, h[:, 1], h[:, 0])
        scores[k] = balanced(y)
        d = y.astype(int) - h[:, 0]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        k,
                        scores[k].mean(),
                        y[~rule].sum(),
                        y[rule].sum(),
                        (d > 0).sum(),
                        (d < 0).sum(),
                        take.sum(),
                        roc_auc_score(rule, probs[k]) if k in probs else "",
                    ],
                )
            )
        )
    controls = np.stack([scores[f"k{i}"] for i in range(10)])
    m = controls.mean(1)
    out = dict(
        max_joint_error=x[:, 20:30].max(),
        flips=int(x[:, 30:].sum()),
        mean=m.mean(),
        median=np.median(m),
        minimum=m.min(),
        maximum=m.max(),
        sd=m.std(ddof=1),
        beaten=int((m < scores["original"].mean()).sum()),
    )
    draws = np.random.default_rng(20901).integers(320, size=(20000, 320))
    scores["permuted"] = controls.mean(0)
    for k in ["permuted", "intact", "local", "parser"]:
        d = scores["original"] - scores[k]
        out[k] = [d.mean(), *np.quantile(d[draws].mean(1), [0.025 / 4, 1 - 0.025 / 4])]
    out["pairing_passes"] = bool(
        out["max_joint_error"] < 1e-5
        and not out["flips"]
        and out["beaten"] == 10
        and out["permuted"][1] > 0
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
