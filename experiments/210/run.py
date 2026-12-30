from pathlib import Path
import numpy as np
import json, time, resource


def auc_tables(score, y, draws):
    # Count wins per pair of tables, then reweight both axes.
    n = len(y)
    s = score.ravel()
    mask = y.ravel()
    idx = np.repeat(np.arange(n), y.shape[1])
    pos = s[mask][:, None]
    neg = s[~mask][None, :]
    pairs = idx[mask][:, None] * n + idx[~mask][None, :]
    wins = np.bincount(
        pairs.ravel(),
        weights=((pos > neg) + 0.5 * (pos == neg)).ravel(),
        minlength=n * n,
    ).reshape(n, n)
    keep = np.flatnonzero(y.any(1))
    counts = np.zeros((len(draws), n))
    np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1)
    total = counts @ y.sum(1)
    num = ((counts @ wins[keep].T) * counts[:, keep]).sum(1)
    return wins.sum() / mask.sum() / (~mask).sum(), num / (total * (y.size - total))


def allocation(take, d):
    return take.mean() * d.mean()


def report():
    c = json.loads(Path("config.yaml").read_text())
    x = np.loadtxt("../209/paired.csv", delimiter=",").reshape(320, 4, 40)
    h = (x[:, :, :2] == x[:, :, 3:5]).all(2)[:, :, None] & (
        x[:, :, 2, None] == x[:, :, 5:7]
    )
    d = h[:, :, 1].astype(int) - h[:, :, 0]
    draws = np.random.default_rng(c["seed"]).integers(320, size=(c["draws"], 320))
    rows = [
        "task,policy,rescues,harms,taken,captured,incurred,missed,net,allocation,within"
    ]
    out = {}
    score = x[:, :, 8]
    gates = dict(
        intact=np.zeros_like(d, bool),
        big=score >= 0.95,
        small=x[:, :, 9] >= 0.85,
        parser=np.tile([False, True, True, True], (320, 1)),
    )
    within = np.zeros(len(draws))
    observed = 0
    for label, sl, sign in [("lookup", slice(0, 1), -1), ("cross", slice(1, 4), 1)]:
        a = d[:, sl]
        value, dist = auc_tables(score[:, sl] * sign, a == sign, draws)
        out[label + "_auc"] = [value, *np.quantile(dist, [0.025 / 3, 1 - 0.025 / 3])]
        for name, t in gates.items():
            b = t[:, sl]
            net = a * b
            alloc = allocation(b, a)
            rows.append(
                ",".join(
                    map(
                        str,
                        [
                            label,
                            name,
                            (a > 0).sum(),
                            (a < 0).sum(),
                            b.sum(),
                            (net > 0).sum(),
                            (net < 0).sum(),
                            ((a > 0) & ~b).sum(),
                            net.mean(),
                            alloc,
                            net.mean() - alloc,
                        ],
                    )
                )
            )
            if name == "big":

                def avg(v):
                    return v.mean(1)[draws].mean(1)

                within += 0.5 * (avg(net) - avg(a) * avg(b))
                observed += 0.5 * (net.mean() - alloc)
    out["within"] = [observed, *np.quantile(within, [0.025 / 3, 1 - 0.025 / 3])]
    out["passes"] = bool(
        out["within"][1] > 0
        and min(out[k + "_auc"][1] for k in ["lookup", "cross"]) > 0.5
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
                updates=0,
            )
        )
    )
