from pathlib import Path
import numpy as np
import json, time
from sklearn.linear_model import LogisticRegression


def fit():
    start = time.monotonic()
    x = np.vstack(
        [
            np.loadtxt(s + ".csv", delimiter=",", skiprows=1)
            for s in ["train", "cal", "val"]
        ]
    )
    assert x.shape == (1600, 576) and np.isfinite(x).all()
    scores = []
    params = {}
    for name, f in zip(["14M", "70M"], [x[:, :192], x[:, 192:]]):
        train = f[:960]
        mean = train.mean(0)
        sd = train.std(0).clip(1e-7)
        y = np.arange(len(train)) % 4 != 0
        m = LogisticRegression(
            C=0.1,
            penalty="l1",
            solver="liblinear",
            random_state=20101,
            tol=1e-8,
            max_iter=1000,
        ).fit((train - mean) / sd, y)
        w = m.coef_[0] / sd
        bias = m.intercept_[0] - w @ mean
        active = np.flatnonzero(w)
        params[name] = dict(
            indices=active.tolist(),
            weights=w[active].tolist(),
            bias=bias,
            iterations=int(m.n_iter_[0]),
        )
        scores.append(
            1 / (1 + np.exp(-np.clip(f[:, active] @ w[active] + bias, -100, 100)))
        )
    Path("model.json").write_text(json.dumps(params, indent=2))
    np.savetxt("scores.csv", np.column_stack(scores), delimiter=",", fmt="%.17g")
    print(time.monotonic() - start)


if __name__ == "__main__":
    fit()
