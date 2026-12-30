import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from run import inputs


def main():
    gap, b, t = inputs()
    rows = np.loadtxt("results.csv", delimiter=",", skiprows=1)
    assert np.array_equal(rows[:, 0], np.r_[-1, np.unique(gap)])
    base = b.reshape(-1, 2).all(1)
    for cut, count, hits, lost in rows:
        q = gap > cut
        y = np.where(q, t, b).reshape(-1, 2).all(1)
        assert (q.sum(), y.sum(), (base & ~y).sum()) == (count, hits, lost)
    null = json.loads(Path("null.json").read_text())
    assert sum(null.values()) == 10000
    top = int(rows[:, 2].max())
    p = (1 + sum(v for k, v in null.items() if int(k) >= top)) / 10001
    beneficial = (rows[:, 2] > rows[0, 2]) & (rows[:, 3] < rows[0, 3])
    oracle = int(np.maximum(b, t).reshape(-1, 2).all(1).sum())
    out = dict(
        top=top,
        oracle=oracle,
        fraction=(top - rows[0, 2]) / (oracle - rows[0, 2]),
        beneficial=int(beneficial.sum()),
        p=p,
        passed=bool(p < 0.05 and beneficial.any()),
    )
    for k, y, x in [("rescue", t > b, gap), ("damage", b > t, -gap)]:
        out[k] = dict(
            auc=float(roc_auc_score(y, x)),
            ap=float(average_precision_score(y, x)),
            prevalence=float(y.mean()),
        )
    if "--save" in sys.argv:
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert json.loads(Path("summary.json").read_text()) == out
    print(out)


if __name__ == "__main__":
    main()
