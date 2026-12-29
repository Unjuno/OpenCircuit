from pathlib import Path
import json, sys, csv, io
import numpy as np


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../11/environment.json").read_text())[
            "frozen_before_and_after"
        ]
    )
    cfg = json.loads(Path("config.yaml").read_text())
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1)
    assert a.shape == (1024, 25) and np.isfinite(a).all()
    pred = a[:, -1].reshape(2, 512)
    scores = a[:, :24].reshape(2, 512, 8, 3)
    logp = scores[:, :, :, 2]
    actual = logp[:, :, 7] - logp[:, :, 4] - logp[:, :, 5] + logp[:, :, 3]
    additive = logp[:, :, 6] - logp[:, :, 4] - logp[:, :, 5] + logp[:, :, 3]
    err = float(np.max(np.abs(additive - pred)))
    assert err < 1e-4
    rng = np.random.default_rng(cfg["seed"])
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow("book path hits mean_nll gains_vs_anchor lost_vs_anchor".split())
    info = {}
    for i, book in enumerate(cfg["books"]):
        y, q = actual[i], pred[i]
        delta = y**2 - (y - q) ** 2
        draws = rng.integers(16, size=(20000, 16))
        ci = np.quantile(delta.reshape(16, 32).mean(1)[draws].mean(1), [0.0125, 0.9875])
        info[str(book)] = dict(
            zero_mse=float((y**2).mean()),
            pred_mse=float(((y - q) ** 2).mean()),
            reduction=float(delta.mean()),
            ci=ci.tolist(),
            mean_interaction=float(y.mean()),
            correlation=float(np.corrcoef(y, q)[0, 1]),
        )
        base = scores[i, :, 3, 0].astype(bool)
        for j, k in enumerate(
            ["14m", "31m", "mean", "anchor", "first", "second", "additive", "joint"]
        ):
            h = scores[i, :, j, 0].astype(bool)
            w.writerow(
                [
                    book,
                    k,
                    h.sum(),
                    scores[i, :, j, 1].mean(),
                    (h & ~base).sum(),
                    (~h & base).sum(),
                ]
            )
    out = dict(
        books=info, max_roundoff=err, passed=all(v["ci"][0] > 0 for v in info.values())
    )
    if "--save" in sys.argv:
        Path("results.csv").write_text(f.getvalue())
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert Path("results.csv").read_text() == f.getvalue()
    assert json.loads(Path("summary.json").read_text()) == out
    print(out)


if __name__ == "__main__":
    main()
