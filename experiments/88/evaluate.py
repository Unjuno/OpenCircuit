from pathlib import Path
import sys, json
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from policy import features, switch, events


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../77/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1)
    assert a.shape == (2048, 13) and np.isfinite(a).all()
    assert np.array_equal(a[:, 12], np.tile([0, 2], 1024))
    t = a[1280:]
    _, pred, gap = features(t[:, :12].reshape(-1, 4, 3))
    ref = t[:, 12]
    p = np.loadtxt("policy.csv", delimiter=",", skiprows=1)
    assert p.shape == (768, 8) and ((p[:, 2:] >= 0) & (p[:, 2:] <= 1)).all()
    cut = json.loads(Path("training.json").read_text())["threshold"]
    d = switch(pred, p[:, 2:5] - p[:, 5:], cut)
    assert np.array_equal(d, p[:, 0]) and np.array_equal(gap.argmax(1), p[:, 1])
    r = np.arange(768)
    h = np.column_stack([pred, pred[r, gap.argmax(1)], pred[r, d]]) == ref[:, None]
    pairs = h.reshape(96, 4, 2, 6).all(2)
    y = pairs[..., 5]
    idx = np.random.default_rng(8801).integers(96, size=(20000, 96))
    csv = "method,queries,pairs,gate_wins,gate_losses\n"
    ci = {}
    for j, name in enumerate(["self", "14m", "31m", "mean", "margin", "gate"]):
        b = pairs[..., j]
        csv += f"{name},{h[:, j].sum()},{b.sum()},{(y & ~b).sum()},{(~y & b).sum()}\n"
        if j < 5:
            delta = y.mean(1) - b.mean(1)
            ci[name] = np.quantile(delta[idx].mean(1), [0.005, 0.995]).tolist()
    dis = pred[:, 1:] != pred[:, 0, None]
    metrics = {}
    for i, (key, target) in enumerate(zip(["rescue", "harm"], events(pred, ref))):
        truth = target[dis]
        score = p[:, 2 + 3 * i : 5 + 3 * i][dis]
        metrics[key] = dict(
            count=len(score),
            positive=int(truth.sum()),
            auc=float(roc_auc_score(truth, score))
            if len(np.unique(truth)) == 2
            else None,
            ap=float(average_precision_score(truth, score)) if truth.any() else None,
            brier=float(brier_score_loss(truth, score)),
        )
    out = dict(
        intervals=ci,
        passed=min(v[0] for v in ci.values()) > 0,
        metrics=metrics,
        overrides=int((d != 0).sum()),
        rescued=int((h[:, 5] & ~h[:, 0]).sum()),
        harmed=int((h[:, 0] & ~h[:, 5]).sum()),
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
