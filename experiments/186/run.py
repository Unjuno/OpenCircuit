import json, time, resource
from pathlib import Path
from scipy.optimize import minimize
from pools import groups, np


def gap(p, w):
    return (p / (p @ w)[:, None]).mean(0).max() - 1


def solve(p, limit):
    n = p.shape[1]
    r = minimize(
        lambda w: -np.log(p @ w).mean(),
        np.ones(n) / n,
        jac=lambda w: -(p / (p @ w)[:, None]).mean(0),
        method="SLSQP",
        bounds=[(0, 1)] * n,
        constraints={
            "type": "eq",
            "fun": lambda w: w.sum() - 1,
            "jac": lambda w: np.ones(n),
        },
        options={"ftol": 1e-13, "maxiter": limit},
    )
    assert r.success, r.message
    return r.x / r.x.sum(), r.nit, r.nfev, r.njev


def report():
    c = json.loads(Path("config.yaml").read_text())
    lock = json.loads(Path("../184/lock.json").read_text())
    z = np.loadtxt("../184/train.csv", delimiter=",", skiprows=1)[:, :72].reshape(
        192, 12, 6
    )
    p = np.exp(-z[:, :, :3].transpose(0, 2, 1).reshape(-1, 12))
    rows = [
        "pool,old_gap,new_gap,old_nll,new_nll,best_vertex,iterations,objective_calls,gradient_calls"
    ]
    out = {}
    for name, cols in groups.items():
        a = p[:, cols]
        old = np.array(lock[name])
        w, n, f, g = solve(a, c["maxiter"])
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        gap(a, old),
                        gap(a, w),
                        -np.log(a @ old).mean(),
                        -np.log(a @ w).mean(),
                        (-np.log(a).mean(0)).min(),
                        n,
                        f,
                        g,
                    ],
                )
            )
        )
        out[name] = dict(weights=w.tolist(), converged=bool(gap(a, w) < c["tolerance"]))
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    start = time.monotonic()
    for f, s in report().items():
        Path(f).write_text(s)
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                model_passes=0,
                donor_updates=0,
            )
        )
    )
