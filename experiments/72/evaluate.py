import json, csv, io, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from run import controls


def main():
    cfg = json.loads(Path("config.yaml").read_text())
    a = np.loadtxt("../71/audit.csv", delimiter=",", skiprows=1537)
    h = a[:, :8].astype(bool)
    old, new, rescue, harm = np.loadtxt(
        "../71/choices.csv", delimiter=",", skiprows=1
    ).T
    old, new = old.astype(int), new.astype(int)
    paths = np.loadtxt("choices.csv", delimiter=",", skiprows=1, dtype=int)
    assert np.array_equal(paths, controls(a[:, 16:], old, new))
    assert np.array_equal(
        (paths[:, 2] == 7).reshape(-1, 8).sum(1), (new == 7).reshape(-1, 8).sum(1)
    )
    r = np.arange(len(a))
    b = h[r, old]
    t = h[:, 7]
    paired = lambda d: d.reshape(256, 4, 2).all(2)
    base = paired(b)
    ceiling = paired(b | t)
    learned = paired(h[r, new])
    possible = int((ceiling & ~base).sum())
    out = dict(
        ceiling=int(ceiling.sum()),
        possible=possible,
        net_fraction=float((learned.sum() - base.sum()) / possible)
        if possible
        else None,
    )
    disagree = a[r, 28 + np.searchsorted([0, 1, 4, 5, 6], old)].astype(bool)
    out["events"] = {}
    for k, label, p in [("rescue", ~b & t, rescue), ("harm", b & ~t, harm)]:
        out["events"][k] = dict(
            auc=float(roc_auc_score(label, p)) if len(np.unique(label)) == 2 else None,
            ap=float(average_precision_score(label, p)) if label.any() else None,
            brier=float(np.mean((p - label) ** 2)),
            prevalence=float(label.mean()),
        )
    for k, m in [("agree", ~disagree), ("disagree", disagree)]:
        out[k] = dict(
            n=int(m.sum()),
            opportunities=int((m & t & ~b).sum()),
            risks=int((m & b & ~t).sum()),
            overrides=int((m & (new == 7)).sum()),
            rescued=int((m & t & ~b & (new == 7)).sum()),
            lost=int((m & b & ~t & (new == 7)).sum()),
        )
    draws = np.random.default_rng(cfg["seed"]).integers(
        256, size=(cfg["draws"], 256), dtype=np.int16
    )
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow("method paired gains losses switches required".split())
    ci = {}
    native = paired(h[:, :7].any(1))
    for k, d in zip(["old", "top", "gap", "matched", "new"], [old, *paths.T, new]):
        y = paired(h[r, d])
        w.writerow(
            [
                k,
                y.sum(),
                (y & ~base).sum(),
                (~y & base).sum(),
                (d == 7).sum(),
                (y & ~native).sum(),
            ]
        )
        if k != "new":
            diff = (learned.astype(int) - y).mean(1)
            ci[k] = np.quantile(
                diff[draws].mean(1), [0.025 / 4, 1 - 0.025 / 4]
            ).tolist()
    out.update(intervals=ci, passed=min(v[0] for v in ci.values()) > 0)
    if "--save" in sys.argv:
        Path("summary.json").write_text(json.dumps(out, indent=2))
        Path("results.csv").write_text(f.getvalue())
    assert Path("results.csv").read_text() == f.getvalue()
    assert json.loads(Path("summary.json").read_text()) == out
    print(out)


if __name__ == "__main__":
    main()
