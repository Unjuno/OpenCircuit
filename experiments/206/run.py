import json, time, resource
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression


def winners(loss):
    return [
        int(np.argmin(loss[a:b]) + a) for a, b in [(0, 24), (24, 72), (0, 4), (24, 32)]
    ]


def run():
    start = time.monotonic()
    x = np.vstack(
        [
            np.loadtxt("../201/" + s + ".csv", delimiter=",", skiprows=1)
            for s in ["train", "cal", "val"]
        ]
    ).reshape(1600, 72, 8)
    cfg = json.loads(Path("config.yaml").read_text())
    y = np.arange(960) % 4 != 0
    models = []
    losses = []
    for j in range(72):
        f = x[:960, j]
        sd = f.std(0).clip(1e-7)
        m = LogisticRegression(C=cfg["C"], tol=1e-8, max_iter=500).fit(
            (f - f.mean(0)) / sd, y
        )
        w = m.coef_[0] / sd
        b = m.intercept_[0] - f.mean(0) @ w
        z = f @ w + b
        losses.append(np.mean(np.logaddexp(0, z) - y * z))
        models.append(
            dict(head=j, weights=w.tolist(), bias=b, iterations=int(m.n_iter_[0]))
        )
    selected = winners(np.array(losses))
    np.savetxt("losses.csv", losses, fmt="%.17g")
    Path("models.json").write_text(json.dumps([models[j] for j in selected], indent=2))
    np.savetxt(
        "features.csv", x[:, selected].reshape(1600, 32), delimiter=",", fmt="%.9g"
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                iterations=sum(m["iterations"] for m in models),
                model_passes=0,
                donor_updates=0,
            )
        )
    )


if __name__ == "__main__":
    run()
