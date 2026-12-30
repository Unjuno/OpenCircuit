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


def concentration(d):
    pos = d.clip(min=0)
    return float(pos.max(1).sum() / pos.sum()) if pos.sum() else 0.0


def report():
    cfg = json.loads(Path("config.yaml").read_text())
    x = np.loadtxt("../184/train.csv", delimiter=",", skiprows=1)
    p = np.exp(
        -x[:, :72].reshape(192, 12, 6)[:, :, :3].transpose(0, 2, 1).reshape(16, 36, 12)
    )
    scores = {}
    iterations = 0
    for name, cols in groups.items():
        a = p[:, :, cols]
        values = []
        for i, test in enumerate(a):
            train = np.delete(a, i, axis=0).reshape(540, len(cols))
            w, n, *_ = solve(train, cfg["limit"])
            iterations += n
            assert gap(train, w) < 1e-6
            values.append(np.log(test @ w))
        scores[name] = np.array(values)
    s = -np.log(p[:, :, 0])
    draws = np.random.default_rng(cfg["seed"]).integers(16, size=(20000, 16))
    rows = ["control,subset,n,mean_gain,positive_count,negative_count"]
    out = dict(iterations=iterations)
    ok = True
    for control in ["intact", "negative"]:
        d = scores["positive"] - scores[control]
        a = np.sort(d, axis=1)
        trimmed = a[:, :-1].mean()
        ok = ok and d.mean() > 0 and trimmed > 0
        out[control] = dict(
            share=concentration(d),
            mean=d.mean(),
            drop_best=trimmed,
            drop_worst=a[:, 1:].mean(),
            descriptive_ci=np.quantile(
                d.mean(1)[draws].mean(1), [0.025, 0.975]
            ).tolist(),
        )
        for label, y in [(f"position{k + 1}", d[:, k::3]) for k in range(3)] + [
            ("low", d[s < 2]),
            ("middle", d[(s >= 2) & (s < 5)]),
            ("high", d[s >= 5]),
        ]:
            rows.append(
                ",".join(
                    map(
                        str,
                        [
                            control,
                            label,
                            y.size,
                            y.mean(),
                            (y > 1e-12).sum(),
                            (y < -1e-12).sum(),
                        ],
                    )
                )
            )
    out.update(concentrated=out["intact"]["share"] >= cfg["threshold"], scale=bool(ok))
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
