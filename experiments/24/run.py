import numpy as np
import json, time
from pathlib import Path


def paired(ok, q):
    return (
        np.take_along_axis(ok, q[..., None], axis=-1)[..., 0]
        .reshape(len(q), -1, 4, 2)
        .all(-1)
        .sum((1, 2))
    )


def main():
    start = time.monotonic()
    h = np.loadtxt("../23/audit.csv", delimiter=",", skiprows=1, dtype=int)[
        2048:
    ].reshape(1, 256, 8, 7)
    q = np.genfromtxt("../23/choices.csv", delimiter=",", names=True, dtype=int)
    rng = np.random.default_rng(24)
    perm = np.stack([rng.permutation(256) for _ in range(20000)])
    result = {}
    for name in ["router", "single"]:
        actions = q[name].reshape(256, 8)
        observed = int(paired(h, actions[None])[0])
        null = np.concatenate([paired(h, actions[p]) for p in np.split(perm, 100)])
        p = float((1 + (null >= observed).sum()) / (len(perm) + 1))
        result[name] = dict(
            observed=observed,
            mean=null.mean(),
            sd=null.std(),
            quantiles=np.quantile(null, [0.025, 0.5, 0.975]).tolist(),
            p=p,
            passes=p < 0.025,
        )
        np.savetxt(
            name + ".csv",
            np.column_stack(np.unique(null, return_counts=True)),
            delimiter=",",
            fmt="%d",
            header="hits,frequency",
            comments="",
        )
    result["seconds"] = time.monotonic() - start
    Path("summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
