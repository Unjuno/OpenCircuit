import numpy as np, json, sys
from pathlib import Path
from sklearn.metrics import roc_auc_score


def task(x):
    return np.column_stack([x[:, 0], x[:, 1:].mean(1)])


def report():
    env = json.loads(Path("stress_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][:1]
    )
    z = np.loadtxt("stress.csv", delimiter=",", skiprows=1).reshape(120, 4, 4, 9)
    assert np.isfinite(z).all()
    np.testing.assert_array_equal(z[:, :, :, 8], z[:, :, :, 7] >= 0.9)
    draws = np.random.default_rng(20301).integers(120, size=(20000, 120))
    rows = ["format,method,lookup,cross,balanced,taken,auc"]
    passed = True
    out = {}
    for j, k in enumerate(["original", "arrow", "separators", "both"]):
        x = z[:, j]
        h = (x[:, :, :2] == x[:, :, 3:5]).all(2)[:, :, None] & (
            x[:, :, 2, None] == x[:, :, 5:7]
        )
        rule = np.tile([False, True, True, True], (120, 1))
        auc = roc_auc_score(rule.flatten(), x[:, :, 7].flatten())
        for name, take in [
            ("intact", np.zeros_like(rule)),
            ("always", np.ones_like(rule)),
            ("parser", rule),
            ("gate", x[:, :, 8].astype(bool)),
        ]:
            y = np.where(take, h[:, :, 1], h[:, :, 0])
            rows.append(
                ",".join(
                    map(
                        str,
                        [
                            k,
                            name,
                            y[:, 0].sum(),
                            y[:, 1:].sum(),
                            task(y).mean(),
                            take.sum(),
                            auc,
                        ],
                    )
                )
            )
        diff = task(y) - task(h[:, :, 0])
        for label, d in [("balanced", diff.mean(1)), ("lookup", diff[:, 0])]:
            ci = np.quantile(d[draws].mean(1), [0.025 / 8, 1 - 0.025 / 8])
            out[k + "_" + label] = [d.mean(), *ci]
            if ci[0] <= (-0.05 if label == "lookup" else 0):
                passed = False
    out["passes"] = passed
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
