import json, sys
from pathlib import Path
import numpy as np


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../85/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1).reshape(8, 15, 5, 13)
    assert np.isfinite(a).all() and np.isin(a[..., [4, 8, 12]], [0, 1]).all()
    np.testing.assert_allclose(
        a[..., 9:12], np.logaddexp(a[..., 1:4], a[..., 5:8]) - np.log(2), atol=1e-5
    )
    # Evaluate the equal mixture directly in float64 without a second vocabulary reduction.
    a[..., 9:12] = np.logaddexp(a[..., 1:4], a[..., 5:8]) - np.log(2)
    best = 1 + a[:, :, 1:, 0].argmax(2)
    t = np.stack([a[:, :, 0], a[np.arange(8)[:, None], np.arange(15), best]], 2)
    low = (
        t[..., 0, None]
        <= json.loads(Path("../97/summary.json").read_text())["threshold"]
    )
    full, short, mix = np.split(t[..., 1:], 3, axis=-1)
    soft = np.where(low, mix, full)
    hard = np.where(low, short, full)
    idx = np.random.default_rng(10101).integers(8, size=(20000, 8))
    csv = "method,valid_logp,misled_logp,balanced,valid_hits,misled_hits,valid_losses,misled_rescues\n"
    ci = {}
    for k, z in zip(
        ["full", "short", "hard", "mix", "soft"], [full, short, hard, mix, soft]
    ):
        d = (soft - z)[..., :3].mean((1, 2, 3))
        if k != "soft":
            ci[k] = np.quantile(d[idx].mean(1), [0.00625, 0.99375]).tolist()
        hit = z[..., 3].astype(bool)
        b = full[..., 3].astype(bool)
        lp = z[..., :3]
        csv += (
            ",".join(
                map(
                    str,
                    [
                        k,
                        *lp.mean((0, 1, 3)),
                        lp.mean(),
                        *hit.sum((0, 1)),
                        (b & ~hit)[:, :, 0].sum(),
                        (hit & ~b)[:, :, 1].sum(),
                    ],
                )
            )
            + "\n"
        )
    out = dict(intervals=ci, passed=min(v[0] for v in ci.values()) > 0)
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
