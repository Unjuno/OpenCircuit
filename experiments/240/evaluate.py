from run import np, json, Path, predict, outcomes, sys
from sklearn.metrics import roc_auc_score, average_precision_score


def report():
    s = np.loadtxt("scores.csv", delimiter=",")
    np.testing.assert_allclose(s, predict(), atol=1e-10)
    x = np.loadtxt("../239/screen.csv", delimiter=",")
    a, b = outcomes(x).reshape(-1, 2).T
    d = b.astype(int) - a
    rows = ["arm,taken,hits,rescue,harm,targeting"]
    counts = {}
    target = {}
    out = {}
    for k, z in zip(
        ["state", "confidence", "digits", "always", "never"],
        [*s.T, np.ones(320), np.zeros(320)],
    ):
        g = z > 0
        r = int((g & (d == 1)).sum())
        l = int((g & (d == -1)).sum())
        counts[k] = int(a.sum()) + r - l
        target[k] = (g * d).mean() - (
            g.reshape(10, 32).mean(0) * d.reshape(10, 32).mean(0)
        ).mean()
        rows.append(",".join(map(str, [k, g.sum(), counts[k], r, l, target[k]])))
        if k in ["state", "confidence", "digits"]:
            out[k] = {
                event: [
                    roc_auc_score(d == sign, z * sign),
                    average_precision_score(d == sign, z * sign),
                ]
                for event, sign in [("rescue", 1), ("harm", -1)]
            }
    out["advance"] = bool(
        target["state"] > 0
        and counts["state"] > max(v for k, v in counts.items() if k != "state")
    )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
