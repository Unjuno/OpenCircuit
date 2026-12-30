from run import np, Path, json, run
import sys
from sklearn.metrics import roc_auc_score


def report():
    s, d, v, ci = run()
    rows = ["task,delta,rescue,harm,rescue_auc,harm_auc"]
    for i, k in enumerate(["lookup", "cross"]):
        sl = slice(0, 1) if i == 0 else slice(1, None)
        y = d[:, sl].ravel()
        z = s[:, sl].ravel()
        auc = [
            roc_auc_score(y == sign, sign * z) if (y == sign).any() else None
            for sign in [1, -1]
        ]
        rows.append(",".join(map(str, [k, v[i], sum(y == 1), sum(y == -1), *auc])))
    return "\n".join(rows) + "\n", json.dumps(
        dict(delta=v.mean(), ci=ci.tolist(), passed=bool(ci[0] > 0)), indent=2
    ) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
