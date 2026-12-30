from data import Path, sys, json
import numpy as np
from sklearn.metrics import roc_auc_score


def report():
    cfg = json.loads(Path("gates.json").read_text())
    ref = json.loads(Path("../220/gates.json").read_text())
    assert cfg["sha"] == ref["sha"] and len(cfg["models"]) == 20
    f = np.loadtxt("../220/features.csv", delimiter=",")[128:]
    x = np.loadtxt("../220/transfer.csv", delimiter=",", dtype=int)
    s = np.loadtxt("scores.csv", delimiter=",")[128:]
    assert s.shape == (512, 21)
    np.testing.assert_array_equal(f[:, 0], s[:, 0])
    m = ref["models"][0]
    score = f[:, 1:9] @ m["weights"] + m["bias"]
    z = np.column_stack([score, s[:, 1:]])
    t = z >= 0
    p = (x[:, :4] == x[:, 6:10]).all(1)
    a = p & (x[:, 4:6] == x[:, 10:12]).all(1)
    b = p & (x[:, 4:6] == x[:, 12:14]).all(1)
    h = np.where(t, b[:, None], a[:, None])
    rates = (h[::4] + h.reshape(128, 4, -1)[:, 1:].mean(1)) / 2
    em = rates.mean(0)
    auc = np.array([roc_auc_score(f[:, 0], v) for v in z.T])
    diff = (t != t[:, 0, None]).sum(0)
    rows = ["seed,kind,auc,balanced,taken,disagreements"]
    for i in range(21):
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        22101 + (i - 1) // 2 if i else 0,
                        "K" if i % 2 else ("joint" if i else "original"),
                        auc[i],
                        em[i],
                        t[:, i].sum(),
                        diff[i],
                    ],
                )
            )
        )
    d = rates[:, 0] - rates[:, 1::2].mean(1)
    ci = np.quantile(
        d[np.random.default_rng(22111).integers(128, size=(20000, 128))].mean(1),
        [0.025, 0.975],
    )
    out = dict(
        passed=bool(not diff[2::2].any() and auc[0] > max(auc[1::2]) and ci[0] > 0),
        gain=d.mean(),
        ci=ci.tolist(),
    )
    for k, v in [("auc", auc), ("balanced", em)]:
        y = v[1::2]
        out[k] = dict(
            mean=y.mean(),
            median=np.median(y),
            sd=y.std(ddof=1),
            minimum=y.min(),
            maximum=y.max(),
            beaten=float((y < v[0]).mean()),
        )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
