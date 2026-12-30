import numpy as np
from pathlib import Path
import json, sys


def choose(a, threshold):
    best = 1 + a[:, :, 1:, 0].argmax(2)
    t = np.stack(
        [a[:, :, 0], a[np.arange(len(a))[:, None], np.arange(a.shape[1]), best]], 2
    )
    drop = t[..., 0] <= threshold
    full, short = t[..., 1:5], t[..., 5:]
    return full, short, np.where(drop[..., None], short, full), drop


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../85/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1).reshape(8, 15, 5, 9)
    assert np.isfinite(a).all() and np.isin(a[..., [4, 8]], [0, 1]).all()
    np.testing.assert_allclose(
        a[..., 5:], np.broadcast_to(a[:, :, :1, 5:], a[..., 5:].shape), atol=1e-5
    )
    cut = json.loads(Path("../97/summary.json").read_text())["threshold"]
    full, short, gate, drop = choose(a, cut)
    d = (gate - full)[..., :3]
    effects = dict(
        full=d.mean((1, 2, 3)),
        short=(gate - short)[..., :3].mean((1, 2, 3)),
        misled=d[:, :, 1].mean((1, 2)),
    )
    ix = np.random.default_rng(9901).integers(8, size=(20000, 8))
    ci = {
        k: np.quantile(v[ix].mean(1), [0.025 / 3, 1 - 0.025 / 3]).tolist()
        for k, v in effects.items()
    }
    passed = min(v[0] for v in ci.values()) > 0
    out = dict(
        intervals=ci,
        drop=drop.sum((0, 1)).tolist(),
        likelihood=passed,
        recovery=bool(passed and gate[:, :, 1, 3].sum() > full[:, :, 1, 3].sum()),
    )
    csv = "method,condition,mean_logp,hits,rescues_vs_full,losses_vs_full\n"
    for k, z in zip(["full", "short", "gate"], [full, short, gate]):
        for i, c in enumerate(["valid", "misled"]):
            y = z[:, :, i, 3].astype(bool)
            b = full[:, :, i, 3].astype(bool)
            csv += f"{k},{c},{z[:, :, i, :3].mean():.9f},{y.sum()},{(y & ~b).sum()},{(~y & b).sum()}\n"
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
