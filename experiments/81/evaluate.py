import json, sys
from pathlib import Path
import numpy as np


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../76/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1, dtype=int)
    assert a.shape == (512, 16) and np.isin(a[:, 15], range(5)).all()
    d = a[:, :15].reshape(512, 3, 5).astype(bool)
    raw, mask, early = np.concatenate(
        [d, d[np.arange(512), :, a[:, 15]][:, :, None]], axis=2
    ).transpose(1, 0, 2)
    assert not (raw & ~mask).any() and not (mask & ~raw & ~early).any()

    def pairs(v):
        return v.reshape(128, 2, 2, 6).all(2)

    r, m = pairs(raw), pairs(mask)
    idx = np.random.default_rng(8101).integers(128, size=(20000, 128))
    ci = {}
    for k, b in zip(
        ["raw_gate", "14m", "31m", "mean"], [r[..., 5], m[..., 0], m[..., 1], m[..., 2]]
    ):
        delta = m[..., 5].mean(1) - b.mean(1)
        ci[k] = np.quantile(delta[idx].mean(1), [0.00625, 0.99375]).tolist()
    out = dict(intervals=ci, passed=min(v[0] for v in ci.values()) > 0)
    csv = "method,raw_pairs,masked_pairs,early_queries,rescued_queries\n"
    for j, k in enumerate(["14m", "31m", "mean", "self", "transfer", "gate"]):
        csv += f"{k},{r[..., j].sum()},{m[..., j].sum()},{early[:, j].sum()},{(mask[:, j] & ~raw[:, j]).sum()}\n"
    if "--save" in sys.argv:
        Path("results.csv").write_text(csv)
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert (
        Path("results.csv").read_text() == csv
        and json.loads(Path("summary.json").read_text()) == out
    )
    print(out, csv)


if __name__ == "__main__":
    main()
