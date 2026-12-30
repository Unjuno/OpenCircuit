import json, time, resource
from pathlib import Path
from scipy.optimize import minimize
from pools import fit, np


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
    cfg = json.loads(Path("config.yaml").read_text())
    old = np.array(
        json.loads(Path("../186/summary.json").read_text())["positive"]["weights"]
    )
    z = np.loadtxt("../184/train.csv", delimiter=",", skiprows=1).reshape(192, 79)
    p = np.exp(
        -z[:, :42].reshape(192, 7, 6)[:, :, :3].transpose(0, 2, 1).reshape(16, 36, 7)
    )
    names = ["base", "projected", "h1", "h6", "h13", "h18", "h23"]
    ids = json.loads(Path("../184/config.yaml").read_text())["train"]
    rows = ["omitted,tv,leader,gain_base,gain_finite,iterations,gap," + ",".join(names)]
    vals = []
    for k, book in enumerate(ids):
        train = np.delete(p, k, axis=0).reshape(-1, 7)
        w, n, *_ = solve(train, cfg["limit"])
        assert gap(train, w) < 1e-6
        test = p[k]
        loss = -np.log(test @ w).mean()
        d = [
            abs(old - w).sum() / 2,
            int(w.argmax() != old.argmax()),
            -np.log(test[:, 0]).mean() - loss,
            -np.log(test @ fit(train)).mean() - loss,
        ]
        vals.append(d)
        rows.append(
            ",".join(
                map(str, [book, d[0], names[w.argmax()], *d[2:], n, gap(train, w), *w])
            )
        )
    tv, sw, b, f = np.array(vals).T
    out = dict(
        max_tv=tv.max(),
        most_influential=ids[tv.argmax()],
        changes=int(sw.sum()),
        unstable=bool(tv.max() > 0.25 or sw.sum() >= 4),
        support=bool(all(d.mean() > 0 and (d > 0).sum() >= 12 for d in [b, f])),
    )
    draws = np.random.default_rng(cfg["seed"]).integers(16, size=(20000, 16))
    for name, d in zip(["base", "finite"], [b, f]):
        out[name] = dict(
            mean=d.mean(),
            wins=int((d > 0).sum()),
            median=np.median(d),
            std=d.std(ddof=1),
            minimum=d.min(),
            maximum=d.max(),
            descriptive_interval=np.quantile(d[draws].mean(1), [0.025, 0.975]).tolist(),
        )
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
