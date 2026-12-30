from pathlib import Path
import numpy as np
import json, sys


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", skiprows=1, delimiter=",", dtype=int)
    assert (
        a.shape == (360, 8)
        and np.isin(a[:, 7], range(4, 9)).all()
        and np.isin(a[:, :7], [0, 1]).all()
    )
    x = a[:, :7].astype(bool)
    assert np.array_equal(x[:, 4], x[:, 0] | x[:, 1])
    for i, j in [(3, 4), (0, 5), (2, 6)]:
        assert not (x[:, i] & ~x[:, j]).any()
    h = x.reshape(8, 15, 3, 7).all(2)
    ix = np.random.default_rng(11401).integers(8, size=(20000, 8))
    names = ["base", "instruct", "mix", "alternate", "union", "base_k", "mix_k"]
    ci = {}
    csv = "method,tokens,suffixes,rule_wins,rule_losses\n"
    for j, k in enumerate(names):
        i = 3 if j < 4 else 4
        y, b = h[:, :, i], h[:, :, j]
        if j in [0, 2, 5, 6]:
            d = y.mean(1) - b.mean(1)
            ci[k] = np.quantile(d[ix].mean(1), [0.00625, 0.99375]).tolist()
        csv += f"{k},{x[:, j].sum()},{b.sum()},{(y & ~b).sum()},{(~y & b).sum()}\n"
    out = dict(
        intervals=ci,
        union=all(ci[k][0] > 0 for k in ["base_k", "mix_k"]),
        alternating=all(ci[k][0] > 0 for k in ["base", "mix"]),
        mean_width=float(a[:, 7].mean()),
        common_token_misses=int((~x[:, 4:].any(1)).sum()),
        common_suffix_misses=int((~h[:, :, 4:].any(2)).sum()),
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
