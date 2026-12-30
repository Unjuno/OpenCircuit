import numpy as np, json, sys
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score
from dates import tables


def task(y):
    a = y.reshape(-1, 4)
    return np.column_stack([a[:, 0], a[:, 1:].mean(1)])


def report():
    cfg = json.loads(Path("config.yaml").read_text())
    env = json.loads(Path("replication_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    )
    lock = json.loads(Path("../201/lock.json").read_text())
    x = np.loadtxt("replication.csv", delimiter=",", skiprows=1)
    assert x.shape == (1280, 18) and np.isfinite(x).all() and not (x[:, 8] == 6).any()
    h = (x[:, :2] == x[:, 3:5]).all(1)[:, None] & (x[:, 2, None] == x[:, 5:8])
    paths = dict(
        intact=h[:, 0],
        always=h[:, 1],
        random=h[:, 2],
        big=(x[:, :3] == x[:, 9:12]).all(1),
        mean=(x[:, :3] == x[:, 12:15]).all(1),
    )
    rule = np.array(
        [
            q[-8:-3] not in [l[:5] for l in q.splitlines()[:-1]]
            for g in tables(cfg)["replication"]
            for q, y in g
        ]
    )
    assert np.array_equal(rule, np.arange(len(x)) % 4 != 0)
    gates = {
        k: x[:, 15 + i] >= lock["models"][k]["threshold"]
        for i, k in enumerate(["14M", "70M"])
    }
    np.testing.assert_array_equal(x[:, 17], np.where(gates["70M"], x[:, 6], x[:, 5]))
    shifted = np.roll(gates["70M"].reshape(-1, 4), 1, axis=0)
    gates["shifted"] = np.random.default_rng(20402).permuted(shifted, axis=1).flatten()
    gates["parser"] = rule
    for k, t in gates.items():
        paths[k] = np.where(t, h[:, 1], h[:, 0])
    rows = ["method,lookup,cross,balanced,rescue,harm,taken"]
    for k, y in paths.items():
        d = y.astype(int) - h[:, 0]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        k,
                        y[~rule].sum(),
                        y[rule].sum(),
                        task(y).mean(),
                        (d > 0).sum(),
                        (d < 0).sum(),
                        int(gates[k].sum()) if k in gates else "",
                    ],
                )
            )
        )
    out = {
        "novel_vs_parser": int((paths["70M"] & ~paths["parser"]).sum()),
        "contrasts": {},
    }
    draws = np.random.default_rng(20401).integers(320, size=(20000, 320))
    passed = True
    for k in [
        "intact",
        "always",
        "random",
        "big",
        "mean",
        "shifted",
        "14M",
        "cross",
        "lookup",
    ]:
        y = task(paths["70M"])
        if k in ["cross", "lookup"]:
            d = (y - task(h[:, 0]))[:, int(k == "cross")]
        else:
            d = (y - task(paths[k])).mean(1)
        ci = np.quantile(d[draws].mean(1), [0.025 / 9, 1 - 0.025 / 9])
        out["contrasts"][k] = [d.mean(), *ci]
        if ci[0] <= (-0.05 if k == "lookup" else 0):
            passed = False
    out["passes"] = passed
    for j, k in enumerate(["14M", "70M"]):
        score = x[:, 15 + j]
        out[k] = {"cross_auc": roc_auc_score(rule, score)}
        for label, event, sign in [
            ("rescue", h[:, 1] & ~h[:, 0], 1),
            ("harm", h[:, 0] & ~h[:, 1], -1),
        ]:
            out[k][label] = [
                int(event.sum()),
                roc_auc_score(event, sign * score),
                average_precision_score(event, sign * score),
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
