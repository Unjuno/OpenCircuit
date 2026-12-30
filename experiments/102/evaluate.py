import json, sys
from pathlib import Path
import numpy as np


def select(a, cut):
    best = 1 + a[:, :, 1:, 0].argmax(2)
    t = np.stack(
        [a[:, :, 0], a[np.arange(len(a))[:, None], np.arange(a.shape[1]), best]], 2
    )
    full, short, mix, self_path, adj = np.split(t[..., 1:], 5, axis=-1)
    high = t[..., 0, None] > cut
    return dict(
        full=full,
        mix=mix,
        context=np.where(high, full, mix),
        neighbor=np.where(high, adj, mix),
        response=np.where(high, self_path, mix),
    ), high


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../85/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1).reshape(8, 8, 5, 21)
    assert np.isfinite(a).all() and np.isin(a[..., 4::4], [0, 1]).all()
    np.testing.assert_allclose(
        a[..., 9:12], np.logaddexp(a[..., 1:4], a[..., 5:8]) - np.log(2), atol=1e-12
    )
    paths, high = select(
        a, json.loads(Path("../97/summary.json").read_text())["threshold"]
    )
    idx = np.random.default_rng(10201).integers(8, size=(20000, 8))
    ci = {}
    csv = "method,valid_logp,misled_logp,balanced,valid_hits,misled_hits,valid_rescues,valid_losses,misled_rescues,misled_losses\n"
    y = paths["response"]
    for k, z in paths.items():
        if k != "response":
            d = (y - z)[..., :3].mean((1, 2, 3))
            ci[k] = np.quantile(d[idx].mean(1), [0.00625, 0.99375]).tolist()
        lp = z[..., :3]
        hit = z[..., 3].astype(bool)
        base = paths["full"][..., 3].astype(bool)
        changes = np.stack([(hit & ~base).sum((0, 1)), (~hit & base).sum((0, 1))], 1)
        csv += (
            ",".join(
                map(
                    str,
                    [
                        k,
                        *lp.mean((0, 1, 3)),
                        lp.mean(),
                        *hit.sum((0, 1)),
                        *changes.flatten(),
                    ],
                )
            )
            + "\n"
        )
    out = dict(
        intervals=ci,
        passed=min(v[0] for v in ci.values()) > 0,
        high=high[..., 0].sum((0, 1)).tolist(),
    )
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
