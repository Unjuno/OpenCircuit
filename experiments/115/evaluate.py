from pathlib import Path
import numpy as np
import json, sys


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1, dtype=int)
    assert a.shape == (128, 13) and np.isin(a, [0, 1]).all()
    assert (np.diff(a[:, 10:], axis=1) <= 0).all() and np.array_equal(a[:, 4], a[:, 12])
    h = a[:, :5].astype(bool)
    c = a[:, 5:10].astype(bool)
    assert np.array_equal(h[::2], c[::2]) and not (h[1::2] & c[1::2]).any()
    idx = np.random.default_rng(11501).integers(8, size=(20000, 8))
    ci = {}
    csv = "method,valid_hits,misled_hits,false_copies,transfer_wins,transfer_losses,novel\n"
    y = h[:, 4]
    for j, k in enumerate(["base", "instruct", "mix", "self", "transfer"]):
        b = h[:, j]
        if j < 4:
            d = (y.astype(int) - b).reshape(8, 16).mean(1)
            ci[k] = np.quantile(d[idx].mean(1), [0.00625, 0.99375]).tolist()
        csv += f"{k},{b[::2].sum()},{b[1::2].sum()},{c[1::2, j].sum()},{(y & ~b).sum()},{(~y & b).sum()},{(b & ~h[:, :2].any(1)).sum()}\n"
    out = dict(
        intervals=ci,
        prefixes=a[:, 10:].reshape(64, 2, 3).sum(0).tolist(),
        passed=bool(
            min(v[0] for v in ci.values()) > 0 and c[1::2, 4].sum() <= c[1::2, 1].sum()
        ),
    )
    if "--save" in sys.argv:
        Path("summary.json").write_text(json.dumps(out, indent=2))
        Path("results.csv").write_text(csv)
    assert (
        json.loads(Path("summary.json").read_text()) == out
        and Path("results.csv").read_text() == csv
    )
    print(out, csv)


if __name__ == "__main__":
    main()
