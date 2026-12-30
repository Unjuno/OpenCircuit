import sys, time, json, itertools
from pathlib import Path

sys.path.insert(0, "../141")
from router import route, np
from lock import load


def subsets(m, k):
    return [dict(m, paths=list(p)) for p in itertools.combinations(m["paths"], k)]


def report():
    x = load("../141/test.csv")
    m = json.loads(Path("../136/choice.json").read_text())[0]
    h = (x[:, 0] > x[:, 1:].max(1)).astype(int)
    missed = ~h[:, :3].any(1)
    rows = [
        "layers,subsets,mean_hits,min_hits,max_hits,mean_novel,mean_losses,mean_actions,parameter_slots,passes_per_candidate"
    ]
    draws = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(16, size=(20000, 16))
    ci = {}
    for k in range(6):
        js = (
            np.stack([route(x, p, p["threshold"]) for p in subsets(m, k)])
            if k
            else np.ones((1, len(x)), int)
        )
        y = h[np.arange(len(x)), js]
        totals = y.sum(1)
        mean = y.mean(0)
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        k,
                        len(js),
                        totals.mean(),
                        totals.min(),
                        totals.max(),
                        mean[missed].sum(),
                        (1 - mean[h[:, 1] == 1]).sum(),
                        (js != 1).sum(1).mean(),
                        44562432 if k else 30494720,
                        k + 2 if k else 1,
                    ],
                )
            )
        )
        if k:
            delta = (mean - prev).reshape(16, 48).mean(1)
            ci[str(k)] = [
                delta.mean(),
                *np.quantile(delta[draws].mean(1), [0.005, 0.995]),
            ]
        prev = mean
    out = dict(marginal_mean_lo_hi=ci, passes=all(a[1] > 1e-12 for a in ci.values()))
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    start = time.perf_counter()
    for f, s in report().items():
        Path(f).write_text(s)
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.perf_counter() - start,
                numpy=np.__version__,
                model_calls=0,
                updates=0,
            )
        )
    )
