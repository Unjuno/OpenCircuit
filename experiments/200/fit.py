import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression


def load(split):
    root = Path("../199")
    env = json.loads((root / f"{split}_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][:1]
    )
    x = np.loadtxt(root / f"{split}_compact.csv", delimiter=",")
    assert x.shape == (
        4 * json.loads(Path("config.yaml").read_text())["counts"][split],
        81,
    )
    assert np.isfinite(x).all()
    hit = (x[:, :2] == x[:, 3:5]).all(1)[:, None] & (x[:, 2, None] == x[:, 5:8])
    return x[:, 9:], hit


def predict(f, model):
    return 1 / (1 + np.exp(-np.clip(f @ model["weights"] + model["bias"], -100, 100)))


def metrics(hit, take):
    h = np.where(take, hit[:, 1], hit[:, 0]).reshape(-1, 4)
    return [int(3 * h[:, 0].sum() + h[:, 1:].sum()), int(h[:, 0].sum())]


def fit():
    f, h = load("train")
    a, b = load("cal")
    v, w = load("val")
    out = {}
    for key in ["event", "crossed"]:
        idx = (h[:, 0] != h[:, 1]) if key == "event" else np.ones(len(f), bool)
        y = h[:, 1] if key == "event" else np.arange(len(f)) % 4 != 0
        mean = f[idx].mean(0)
        scale = f[idx].std(0).clip(1e-7)
        clf = LogisticRegression(C=0.1, max_iter=1000, tol=1e-9).fit(
            (f[idx] - mean) / scale, y[idx]
        )
        weights = clf.coef_[0] / scale
        model = dict(
            weights=weights.tolist(),
            bias=clf.intercept_[0] - mean @ weights,
            examples=int(idx.sum()),
            iterations=int(clf.n_iter_[0]),
        )
        scores = predict(a, model)
        model["threshold"] = max(
            np.arange(1, 20) / 20,
            key=lambda t: (metrics(b, scores >= t)[0], -(scores >= t).sum(), t),
        )
        out[key] = model
    vals = {
        k: metrics(w, decision(v, out, k))
        for k in ["never", "event", "crossed", "always"]
    }
    out.update(validation=vals, selected=max(vals, key=vals.get))
    return out


def decision(features, models, key):
    if key in ("never", "always"):
        return np.full(len(features), key == "always")
    return predict(features, models[key]) >= models[key]["threshold"]


if __name__ == "__main__":
    Path("lock.json").write_text(json.dumps(fit(), indent=2))
