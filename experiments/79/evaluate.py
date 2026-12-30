from pathlib import Path
import json, sys, runpy
import numpy as np

expectation = runpy.run_path("../78/evaluate.py")["expectation"]


def compare(obs, base, g, s, y):
    return [obs.mean() - base.mean(), obs.mean() - expectation(g, s, y).mean()]


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../74/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1)
    assert a.shape == (2048, 12) and np.isfinite(a).all()
    old = a[np.arange(len(a)), a[:, 8].astype(int)].reshape(-1, 2)
    alt = a[:, 7].reshape(-1, 2)
    agree = a[:, 9].astype(bool).reshape(-1, 2)
    weights = np.array([1, 2])
    groups = np.arange(1024) % 4 * 4 + agree @ weights
    actions = (agree & (a[:, 10].reshape(-1, 2) > 0)) @ weights
    outcomes = np.stack([np.where(i & weights, alt, old).all(1) for i in range(4)], 1)
    obs = outcomes[np.arange(1024), actions]
    base = outcomes[:, 0]
    rng = np.random.default_rng(7901)
    boot = []
    for _ in range(20000):
        ix = (rng.integers(256, size=(256, 1)) * 4 + np.arange(4)).ravel()
        boot.append(compare(obs[ix], base[ix], groups[ix], actions[ix], outcomes[ix]))
    ci = np.quantile(boot, [0.0125, 0.9875], axis=0)
    counts = a[:, :4].reshape(1024, 2, 4).all(1).sum(0)
    out = dict(
        contrasts=["incumbent", "matched_random"],
        changes=compare(obs, base, groups, actions, outcomes),
        lower=ci[0].tolist(),
        upper=ci[1].tolist(),
        rescues=int((obs & ~base).sum()),
        harms=int((base & ~obs).sum()),
        passed=bool(ci.min() > 0 and obs.sum() > counts.max()),
    )
    csv = "method,hits\n" + "".join(
        f"{k},{v}\n"
        for k, v in zip(
            ["14m", "31m", "70m", "mean3", "old", "shared", "random_expected"],
            [
                *counts,
                base.sum(),
                obs.sum(),
                expectation(groups, actions, outcomes).sum(),
            ],
        )
    )
    if "--save" in sys.argv:
        Path("results.csv").write_text(csv)
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert (
        Path("results.csv").read_text() == csv
        and json.loads(Path("summary.json").read_text()) == out
    )
    print(out)


if __name__ == "__main__":
    main()
