import json, time, resource
from pathlib import Path
import numpy as np


def oracle(z, offset):
    bank = np.concatenate([z[:, :3], z[:, offset::3]], 1)
    return bank[:, :, 3:].all(2).any(1).astype(float), -bank[:, :, :3].mean(2).min(1)


def pvalue(d):
    bits = np.arange(2 ** len(d))[:, None] >> np.arange(len(d)) & 1
    return np.mean(abs(((2 * bits - 1) * d).sum(1)) >= abs(d.sum()) - 1e-12)


def report():
    c = json.loads(Path("config.yaml").read_text())
    n = c["books"]
    draws = np.random.default_rng(c["seed"]).integers(n, size=(c["draws"], n))
    rows = ["phase,metric,positive,reverse,gain,lo,hi,p,adjusted_p"]
    out = {}
    for stage in c["sources"]:
        z = np.loadtxt(f"../{stage}/train.csv", delimiter=",", skiprows=1).reshape(
            192, 18, 6
        )
        for metric, a, b in zip(["em", "negative_nll"], oracle(z, 3), oracle(z, 4)):
            d = (a - b).reshape(n, 12).mean(1)
            p = pvalue(d)
            adj = min(1, 4 * p)
            ci = np.quantile(d[draws].mean(1), [0.025, 0.975])
            rows.append(
                ",".join(
                    map(str, [stage, metric, a.mean(), b.mean(), d.mean(), *ci, p, adj])
                )
            )
            out[f"{stage}_{metric}"] = bool(d.mean() > 0 and adj < 0.05)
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
                updated=0,
            )
        )
    )
