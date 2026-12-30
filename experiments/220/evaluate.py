from data import json, Path, sys, pairs
import numpy as np
from sklearn.metrics import roc_auc_score


def report():
    env = json.loads(Path("environment.json").read_text())
    cfg = json.loads(Path("gates.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"] == json.loads(Path("../215/smol.json").read_text())["frozen"]
    )
    assert (
        cfg["sha"] == json.loads(Path("../215/environment.json").read_text())["frozen"]
    )
    x = np.loadtxt("transfer.csv", delimiter=",", dtype=int)
    f = np.loadtxt("features.csv", delimiter=",")
    assert x.shape == (512, 14) and f.shape == (640, 17)
    assert np.isfinite(f).all()
    np.testing.assert_array_equal(f[:, 0], np.arange(640) % 4 != 0)
    parser = f[128:, 0].astype(bool)
    prefix = (x[:, :4] == x[:, 6:10]).all(1)
    a = prefix & (x[:, 4:6] == x[:, 10:12]).all(1)
    b = prefix & (x[:, 4:6] == x[:, 12:14]).all(1)
    gates = dict(
        intact=np.zeros_like(parser), always=np.ones_like(parser), parser=parser
    )
    auc = {}
    for i, k in enumerate(["donor", "scrambled"]):
        m = cfg["models"][i]
        score = f[128:, 1 + 8 * i : 9 + 8 * i] @ m["weights"] + m["bias"]
        gates[k] = score >= 0
        auc[k] = roc_auc_score(parser, score)
    rates = {}
    hits = {}
    rows = [
        "method,lookup,cross,balanced,taken,rescue,harm,lookup_interventions,cross_interventions"
    ]
    for k, t in gates.items():
        y = np.where(t, b, a)
        hits[k] = y
        rates[k] = (y[::4] + y.reshape(-1, 4)[:, 1:].mean(1)) / 2
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        k,
                        y[~parser].sum(),
                        y[parser].sum(),
                        rates[k].mean(),
                        t.sum(),
                        (y & ~a).sum(),
                        (~y & a).sum(),
                        t[~parser].sum(),
                        t[parser].sum(),
                    ],
                )
            )
        )
    contrasts = ["intact", "always", "lookup", "parser", "scrambled"]
    d = np.column_stack(
        [
            rates["donor"] - rates[k]
            if k != "lookup"
            else hits["donor"][::4].astype(int) - a[::4]
            for k in contrasts
        ]
    )
    rng = np.random.default_rng(22001)
    sims = np.vstack([d[rng.integers(128, size=(500, 128))].mean(1) for _ in range(40)])
    bounds = np.quantile(sims, [0.025 / 3, 1 - 0.025 / 3], axis=0)
    out = dict(
        passed=bool((bounds[0, :3] > [0, 0, -0.03]).all()),
        auc=auc,
        contrasts=dict(zip(contrasts, np.column_stack([d.mean(0), bounds.T]).tolist())),
    )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
