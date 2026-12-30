from pathlib import Path
import json, sys
import numpy as np


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../85/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1)
    assert a.shape == (256, 10) and np.array_equal(a[:, 9], np.tile([0, 2], 128))
    lp = a[:, :9].reshape(256, 3, 3)
    np.testing.assert_allclose(np.exp(lp).sum(2), 1, atol=1e-6)
    ref = a[:, 9].astype(int)
    actual = lp[np.arange(256), :, ref]
    hit = lp.argmax(2) == ref[:, None]
    damage = actual[:, 0] - actual[:, 1]
    gain = actual[:, 2] - actual[:, 0]
    idx = np.random.default_rng(9001).integers(32, size=(20000, 32))
    ci = {}
    for k, v in zip(["damage", "gain"], [damage, gain]):
        ci[k] = np.quantile(
            v.reshape(32, 8).mean(1)[idx].mean(1), [0.0125, 0.9875]
        ).tolist()
    out = dict(
        intervals=ci,
        passed=min(x[0] for x in ci.values()) > 0,
        sensitive=int((damage > 0).sum()),
        both=int(((damage > 0) & (gain > 0)).sum()),
    )
    csv = "method,mean_log_probability,queries,pairs\n"
    for j, name in enumerate(["base", "deleted", "self"]):
        csv += f"{name},{actual[:, j].mean():.9f},{hit[:, j].sum()},{hit[:, j].reshape(-1, 2).all(1).sum()}\n"
    if "--save" in sys.argv:
        Path("results.csv").write_text(csv)
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert (
        json.loads(Path("summary.json").read_text()) == out
        and Path("results.csv").read_text() == csv
    )
    print(out, csv)


if __name__ == "__main__":
    main()
