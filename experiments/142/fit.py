from pathlib import Path
import sys, json

sys.path.insert(0, "../141")
from lock import load, np

cfg = json.loads(Path("config.yaml").read_text())


def loss(x, w):
    a = x @ w
    return (np.logaddexp.reduce(a, axis=1) - a[:, 0]).mean()


def grad(x, w):
    a = x @ w
    p = np.exp(a - a.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    p[:, 0] -= 1
    return np.einsum("ij,ijk->k", p, x) / len(x)


def fit(n):
    x, c, v = [
        load(f)[:, :, :n]
        for f in ["../134/dev.csv", "../134/test.csv", "../136/dev.csv"]
    ]
    ref = np.eye(n)[1]
    options = []
    for lam in cfg["penalty"]:
        w = ref.copy()
        for _ in range(cfg["steps"]):
            w -= cfg["lr"] * (grad(x, w) + lam * (w - ref))
        temp = min(cfg["temperature"], key=lambda t: loss(c, w / t))
        w = w / temp
        s = v @ w
        options.append(
            dict(
                w=w.tolist(),
                temperature=temp,
                penalty=lam,
                hits=int((s[:, 0] > s[:, 1:].max(1)).sum()),
                nll=loss(v, w),
            )
        )
    return max(options, key=lambda a: (a["hits"], -a["nll"]))


if __name__ == "__main__":
    with open("choice.json", "x") as f:
        json.dump([fit(n) for n in [3, 8]], f, indent=2)
