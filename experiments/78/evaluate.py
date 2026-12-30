import json, sys, time
from pathlib import Path
import numpy as np


def expectation(groups, actions, outcomes):
    result = np.zeros(len(groups))
    for k in range(16):
        mask = groups == k
        if mask.any():
            freq = np.bincount(actions[mask], minlength=4) / mask.sum()
            result[mask] = outcomes[mask] @ freq
    return result


def main():
    start = time.monotonic()
    cfg = json.loads(Path("config.yaml").read_text())
    rng = np.random.default_rng(cfg["seed"])
    n = cfg["draws"]
    a = np.loadtxt("../74/audit.csv", delimiter=",", skiprows=1)
    old = a[np.arange(1024), a[:, 8].astype(int)].reshape(-1, 2)
    alt = a[:, 7].reshape(-1, 2)
    agree = a[:, 9].astype(bool).reshape(-1, 2)
    weights = np.array([1, 2])
    groups = np.arange(512) % 4 * 4 + agree @ weights
    actions = (agree & (a[:, 10].reshape(-1, 2) > 0)) @ weights
    outcomes = np.stack([np.where(i & weights, alt, old).all(1) for i in range(4)], 1)
    obs = outcomes[np.arange(512), actions]
    assert obs.sum() == 204 and outcomes[:, 0].sum() == 197
    null = np.zeros(n, dtype=int)
    for k in np.unique(groups):
        ids = np.flatnonzero(groups == k)
        perm = rng.permuted(np.broadcast_to(actions[ids], (n, len(ids))), axis=1)
        null += outcomes[ids, perm].sum(1)
    expected = expectation(groups, actions, outcomes)
    boot = []
    for _ in range(n):
        ix = (rng.integers(128, size=(128, 1)) * 4 + np.arange(4)).ravel()
        boot.append(
            obs[ix].mean() - expectation(groups[ix], actions[ix], outcomes[ix]).mean()
        )
    ci = np.quantile(boot, [0.025, 0.975]).tolist()
    p = float((1 + (null >= obs.sum()).sum()) / (n + 1))
    out = dict(
        expected=float(expected.sum()),
        observed=int(obs.sum()),
        p=p,
        ci=ci,
        flag=bool(p < 0.05 and ci[0] > 0),
    )
    csv = "hits,draws\n" + "".join(
        f"{k},{v}\n" for k, v in zip(*np.unique(null, return_counts=True))
    )
    if "--save" in sys.argv:
        Path("results.csv").write_text(csv)
        Path("summary.json").write_text(json.dumps(out, indent=2))
        Path("environment.json").write_text(
            json.dumps(
                dict(
                    numpy=np.__version__,
                    seconds=time.monotonic() - start,
                    model_calls=0,
                    updated=0,
                ),
                indent=2,
            )
        )
    assert (
        Path("results.csv").read_text() == csv
        and json.loads(Path("summary.json").read_text()) == out
    )
    print(out)


if __name__ == "__main__":
    main()
