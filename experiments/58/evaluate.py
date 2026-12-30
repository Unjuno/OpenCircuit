import sys, csv, io, json
from pathlib import Path
import numpy as np


def indices(seed):
    x = np.random.default_rng(seed).integers(16, size=(20000, 2, 16))
    return (x + np.array([0, 16])[:, None]).reshape(-1, 32)


def interval(diff, idx):
    blocks = diff.reshape(32, 32).mean(1)
    return np.quantile(blocks[idx].mean(1), [0.0025, 0.9975]).tolist()


def main():
    cfg = json.loads(Path("config.yaml").read_text())
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../11/environment.json").read_text())[
            "frozen_before_and_after"
        ]
    )
    data = np.loadtxt("audit.csv", delimiter=",", skiprows=1)
    assert data.shape == (1024, 20) and np.isfinite(data).all()
    q = np.loadtxt("choices.csv", skiprows=1, dtype=int)
    assert q.shape == (1024,) and np.isin(q, range(5)).all()
    h = data[:, :5].astype(bool)
    loss = data[:, 15:]
    idx = indices(cfg["seed"])
    rows = np.arange(1024)
    y = h[rows, q]
    z = loss[rows, q]
    out = {}
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow("book path hits nll ppl gate_gains gate_losses chosen".split())
    for i, name in enumerate(["14m", "31m", "mean", "self", "transfer", "gate"]):
        a, b = (h[:, i], loss[:, i]) if i < 5 else (y, z)
        if i < 5:
            out[name] = dict(
                em=interval(y.astype(int) - a, idx), nll=interval(b - z, idx)
            )
        for book, s in [
            (158, slice(0, 512)),
            (768, slice(512, None)),
            ("all", slice(None)),
        ]:
            w.writerow(
                [
                    book,
                    name,
                    a[s].sum(),
                    b[s].mean(),
                    np.exp(b[s].mean()),
                    (y[s] & ~a[s]).sum(),
                    (~y[s] & a[s]).sum(),
                    (q[s] == i).sum() if i < 5 else len(q[s]),
                ]
            )
    summary = dict(
        intervals=out,
        oracle=int(h.any(1).sum()),
        passed=all(v[0] > 0 for pair in out.values() for v in pair.values()),
    )
    if "--save" in sys.argv:
        Path("results.csv").write_text(f.getvalue())
        Path("summary.json").write_text(json.dumps(summary, indent=2))
    assert json.loads(Path("summary.json").read_text()) == summary
    assert Path("results.csv").read_text() == f.getvalue()
    print(summary)


if __name__ == "__main__":
    main()
