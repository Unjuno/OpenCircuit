from run import Path, json, np, winners
from sklearn.metrics import roc_auc_score
import sys


def hits(split):
    a = np.loadtxt(f"../199/{split}_compact.csv", delimiter=",")
    return (a[:, :2] == a[:, 3:5]).all(1)[:, None] & (a[:, 2, None] == a[:, 5:7])


def counts(h, take):
    y = np.where(take, h[:, 1], h[:, 0]).reshape(-1, 4)
    a, b = int(y[:, 0].sum()), int(y[:, 1:].sum())
    return 3 * a + b, a, b


def report():
    models = json.loads(Path("models.json").read_text())
    loss = np.loadtxt("losses.csv")
    assert winners(loss) == [m["head"] for m in models]
    data = np.loadtxt("features.csv", delimiter=",").reshape(1600, 4, 8)
    cal, val = hits("cal"), hits("val")
    base = counts(val, False)
    rows = ["model,head,train_loss,threshold,lookup,cross,balanced,auc,passes"]
    for j, name in enumerate(["14M", "70M", "14M_first", "70M_first"]):
        m = models[j]
        f = data[:, j]
        z = f @ m["weights"] + m["bias"]
        y = np.arange(960) % 4 != 0
        np.testing.assert_allclose(
            loss[m["head"]], (np.logaddexp(0, z[:960]) - y * z[:960]).mean(), atol=1e-7
        )
        p = 1 / (1 + np.exp(-np.clip(z, -100, 100)))
        a, b = np.split(p[960:], 2)
        threshold = max(
            np.arange(1, 20) / 20,
            key=lambda t: (counts(cal, a >= t)[0], -(a >= t).sum(), t),
        )
        score, n, k = counts(val, b >= threshold)
        m.update(threshold=threshold, passes=bool(score > base[0] and n >= base[1] - 4))
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        m["head"] % 24 if j % 2 == 0 else m["head"] - 24,
                        loss[m["head"]],
                        threshold,
                        n,
                        k,
                        score / 480,
                        roc_auc_score(np.arange(len(b)) % 4 != 0, b),
                        m["passes"],
                    ],
                )
            )
        )
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(models, indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
