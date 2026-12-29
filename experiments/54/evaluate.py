import io, csv, json, sys
from pathlib import Path
import numpy as np


def cost(q, width):
    def dense(d):
        return 2 * 72 * d * d * 18 + 4 * 50304 * d

    extra = len(q) if width == 10 else int((q == 4).sum())
    large = int((q != 0).sum()) if width == 2 else len(q)
    return extra, large, ((len(q) + extra) * dense(128) + large * dense(256)) / 1e9


def main():
    c = json.loads(Path("config.yaml").read_text())
    a = np.loadtxt("choices.csv", delimiter=",", skiprows=1, dtype=int)
    assert np.isin(a, [0, 1, 2, 4]).all() and a.shape == (2048, 3)
    assert np.array_equal(
        a[:, -1],
        np.genfromtxt("../51/choices.csv", delimiter=",", names=True, dtype=int)[
            "mixed"
        ],
    )
    h = np.loadtxt("../51/audit.csv", delimiter=",", skiprows=641, dtype=int).astype(
        bool
    )
    hits = h[np.arange(2048)[:, None], a].reshape(2, 512, 2, 3).all(2)
    draws = np.random.default_rng(c["seed"]).integers(
        512, size=(c["draws"], 512), dtype=np.int16
    )
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "width colon equals paired deletion_calls large_calls dense_gflops".split()
    )
    out = {}
    for i, d in enumerate([2, 8, 10]):
        y = hits[:, :, i]
        n, m, g = cost(a[:, i], d)
        w.writerow([d, *y.sum(1), y.sum(), n, m, g])
        if d == 10:
            continue
        delta = (y.astype(int) - hits[:, :, 2]).mean(0)
        ci = np.quantile(delta[draws].mean(1), [0.0125, 0.9875]).tolist()
        saved = 1 - n / len(a)
        out[str(d)] = dict(
            ci=ci,
            avoided=saved,
            passed=ci[0] > -c["margin"] and saved >= c["min_saved"],
        )
    if "--save" in sys.argv:
        Path("results.csv").write_text(f.getvalue())
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert Path("results.csv").read_text() == f.getvalue()
    assert json.loads(Path("summary.json").read_text()) == out
    print(out)


if __name__ == "__main__":
    main()
