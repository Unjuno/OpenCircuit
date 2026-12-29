from pathlib import Path
import sys, json, csv, io
import numpy as np


def contrast(x, hi):
    return (x * hi).sum(-1) / 4 - (x * ~hi).sum(-1) / 12


def main():
    c = json.loads(Path("config.yaml").read_text())
    a = np.loadtxt("../67/audit.csv", delimiter=",", skiprows=1).reshape(
        3, 2, 16, 16, 10
    )
    q = (
        np.loadtxt("choices.csv", skiprows=1, dtype=int)
        .astype(bool)
        .reshape(a.shape[:-1])
    )
    for row, mask in zip(a[..., 8].reshape(-1, 16), q.reshape(-1, 16)):
        assert sorted(np.flatnonzero(mask)) == sorted(
            sorted(range(16), key=lambda i: -row[i])[:4]
        )
    delta = a[..., 5] - a[..., 1]
    b, h = [a[..., j].astype(bool) for j in [0, 4]]
    rng = np.random.default_rng(c["seed"])
    idx = rng.integers(16, size=(2, c["draws"], 16))
    out = {}
    for key, arr in [("absolute", abs(delta)), ("signed", delta)]:
        mat = contrast(arr, q).mean(0)
        sampled = np.stack([mat[i][idx[i]] for i in range(2)]).mean((0, 2))
        out[key] = dict(
            effect=float(mat.mean()), ci=np.quantile(sampled, [0.0125, 0.9875]).tolist()
        )
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow("rule calls hits gains harms logp_gain".split())
    for name, m in [
        ("anchor", q & False),
        ("high", q),
        ("low", ~q),
        ("joint", q | True),
    ]:
        y = np.where(m, h, b)
        w.writerow(
            [name, m.sum(), y.sum(), (y & ~b).sum(), (~y & b).sum(), (delta * m).mean()]
        )
    out["passed"] = bool(
        all(x["ci"][0] > 0 for x in out.values()) and np.where(q, h, b).sum() > b.sum()
    )
    if "--save" in sys.argv:
        Path("summary.json").write_text(json.dumps(out, indent=2))
        Path("results.csv").write_text(f.getvalue())
    assert Path("results.csv").read_text() == f.getvalue()
    assert json.loads(Path("summary.json").read_text()) == out
    print(out)


if __name__ == "__main__":
    main()
