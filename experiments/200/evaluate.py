from fit import np, json, Path, decision, fit
from dates import tables
from sklearn.metrics import roc_auc_score, average_precision_score
import sys


def report():
    cfg = json.loads(Path("config.yaml").read_text())
    env = json.loads(Path("test_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    )
    lock = json.loads(Path("lock.json").read_text())
    replay = fit()
    assert (
        lock["selected"] == replay["selected"]
        and lock["validation"] == replay["validation"]
    )
    for k in ("event", "crossed"):
        for field in ("weights", "bias", "threshold"):
            np.testing.assert_allclose(lock[k][field], replay[k][field], atol=1e-6)
    x = np.loadtxt("test.csv", delimiter=",", skiprows=1)
    assert x.shape == (640, 89) and np.isfinite(x).all()
    ok = (x[:, :2] == x[:, 3:5]).all(1)
    h = ok[:, None] & (x[:, 2, None] == x[:, 5:8])
    f = x[:, 9:81]
    selected = decision(f, lock, lock["selected"])
    np.testing.assert_array_equal(selected, x[:, 87])
    np.testing.assert_array_equal(np.where(selected, x[:, 6], x[:, 5]), x[:, 88])
    rule = np.array(
        [
            q[-8:-3] not in [l[:5] for l in q.splitlines()[:-1]]
            for group in tables(cfg)["test"]
            for q, y in group
        ]
    )
    assert np.array_equal(rule, np.arange(len(x)) % 4 != 0)
    take = {k: decision(f, lock, k) for k in ["event", "crossed"]}
    take.update(rule=rule, selected=selected)
    paths = {
        "intact": h[:, 0],
        "always": h[:, 1],
        "random": h[:, 2],
        "70M": (x[:, :3] == x[:, 81:84]).all(1),
        "mean": (x[:, :3] == x[:, 84:87]).all(1),
    }
    paths.update({k: np.where(mask, h[:, 1], h[:, 0]) for k, mask in take.items()})
    out = dict(selected=lock["selected"], contrasts={})
    rows = ["method,lookup,cross,balanced,rescue,harm,taken"]

    def task(y):
        t = y.reshape(-1, 4)
        return np.column_stack([t[:, 0], t[:, 1:].mean(1)])

    for k, y in paths.items():
        d = y.astype(int) - h[:, 0]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        k,
                        y[::4].sum(),
                        y[rule].sum(),
                        task(y).mean(),
                        (d > 0).sum(),
                        (d < 0).sum(),
                        int(take[k].sum()) if k in take else "",
                    ],
                )
            )
        )
    draws = np.random.default_rng(20001).integers(160, size=(20000, 160))
    passed = lock["selected"] in ["event", "crossed"]
    for k in ["intact", "always", "random", "70M", "mean", "lookup", "cross"]:
        y = task(paths["selected"])
        if k in ("lookup", "cross"):
            d = (y - task(h[:, 0]))[:, int(k == "cross")]
        else:
            d = (y - task(paths[k])).mean(1)
        ci = np.quantile(d[draws].mean(1), [0.025 / 7, 1 - 0.025 / 7])
        out["contrasts"][k] = [d.mean(), *ci]
        if ci[0] <= (-0.05 if k == "lookup" else 0):
            passed = False
    out["passes"] = passed
    for k in ["event", "crossed"]:
        scores = f @ lock[k]["weights"] + lock[k]["bias"]
        for label, event, sign in [
            ("rescue", h[:, 1] & ~h[:, 0], 1),
            ("harm", h[:, 0] & ~h[:, 1], -1),
        ]:
            if 0 < event.sum() < len(x):
                out[k + "_" + label] = [
                    roc_auc_score(event, sign * scores),
                    average_precision_score(event, sign * scores),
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
