from pathlib import Path
import json, time, scipy
from scipy.optimize import linprog
import numpy as np

tol = json.loads(Path("config.yaml").read_text())["tol"]


def bound(x):
    d = x[0] - x[1:]
    n = d.shape[1]
    r = linprog(
        np.r_[np.zeros(n), -1],
        A_ub=np.column_stack([-d, np.ones(len(d))]),
        b_ub=np.zeros(len(d)),
        A_eq=[np.r_[np.ones(n), 0]],
        b_eq=[1],
        bounds=[(0, None)] * n + [(None, None)],
        method="highs",
    )
    assert r.success
    margin = (d @ r.x[:-1]).min()
    assert abs(margin + r.fun) < tol and margin + tol >= d.min(0).max()
    return margin


def report():
    summary = {}
    descriptors = ["split,layer,mean_abs_shift,margin_shift,rescued,harmed,changed"]
    rows = ["split,index,controls,expanded"]
    for split in ["dev", "test"]:
        x = np.loadtxt("../134/" + split + ".csv", delimiter=",", skiprows=1).reshape(
            36, 5, 8
        )
        layers = json.loads(Path("../134/config.yaml").read_text())["bank"]
        margins = x[:, 0] - x[:, 1:].max(1)
        wins = margins > 0
        top = x.argmax(1)
        for j, h in enumerate(layers, 3):
            descriptors.append(
                ",".join(
                    map(
                        str,
                        [
                            split,
                            h,
                            abs(x[:, :, j] - x[:, :, 1]).mean(),
                            (margins[:, j] - margins[:, 1]).mean(),
                            (wins[:, j] & ~wins[:, 1]).sum(),
                            (~wins[:, j] & wins[:, 1]).sum(),
                            (top[:, j] != top[:, 1]).sum(),
                        ],
                    )
                )
            )
        scores = np.array([[bound(a[:, :3]), bound(a)] for a in x])
        assert (scores[:, 1] + tol >= scores[:, 0]).all()
        assert (abs(scores) > tol).all(), "unresolved"
        for i, (a, b) in enumerate(scores):
            rows.append(f"{split},{i},{a:.12g},{b:.12g}")
        a, b = (scores > tol).sum(0)
        summary[split] = dict(controls=int(a), expanded=int(b), new=int(b - a))
    summary["passes"] = all(v["new"] > 0 for v in summary.values())
    return {
        "descriptors.csv": "\n".join(descriptors) + "\n",
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(summary, indent=2) + "\n",
    }


if __name__ == "__main__":
    start = time.perf_counter()
    for f, s in report().items():
        Path(f).write_text(s)
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.perf_counter() - start,
                scipy=scipy.__version__,
                numpy=np.__version__,
                model_calls=0,
                updates=0,
            )
        )
    )
