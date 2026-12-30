import json, time, sys
from pathlib import Path
from math import comb
import numpy as np

sys.path.insert(0, "../137")
from router import route


def dist(actions, k):
    dp = np.zeros((k + 1, 2 * k + 1))
    dp[0, k] = 1
    for a in actions:
        p = np.bincount(np.array(a) + 1, minlength=3) / len(a)
        for j in range(k, 0, -1):
            dp[j] += np.convolve(dp[j - 1], p, "same")
    z = dp[k] / comb(len(actions), k)
    assert np.isclose(z.sum(), 1)
    return z


def report():
    x = np.loadtxt("../137/test.csv", delimiter=",", skiprows=1).reshape(192, 5, 8)
    m = json.loads(Path("../136/choice.json").read_text())[0]
    j = route(x, m, m["threshold"])
    hit = (x[:, 0] > x[:, 1:].max(1)).astype(int)
    top = x.argmax(1)
    changed = top[:, 3:] != top[:, 1, None]
    gain = hit[:, 3:] - hit[:, 1, None]
    obs = int((hit[np.arange(len(x)), j] - hit[:, 1]).sum())
    total = int((j != 1).sum())
    rows = ["control,net,probability"]
    out = {}
    for name in ["book", "question"]:
        z = np.ones(1)
        for start in range(0, len(x), 12):
            ids = range(start, start + 12)
            k = sum(int(j[i] != 1) for i in ids)
            if not k:
                continue
            actions = [
                gain[i, changed[i]]
                for i in ids
                if changed[i].any() and (name == "book" or j[i] != 1)
            ]
            assert len(actions) >= k
            z = np.convolve(z, dist(actions, k))
        support = np.arange(-total, total + 1)
        rows.extend(f"{name},{i},{p:.15g}" for i, p in zip(support, z))
        out[name] = dict(mean=support @ z, tail=z[support >= obs].sum())
    out["passes"] = all(
        v["tail"] < json.loads(Path("config.yaml").read_text())["alpha"]
        for v in out.values()
    )
    out["observed"] = obs
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    start = time.perf_counter()
    for f, s in report().items():
        Path(f).write_text(s)
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.perf_counter() - start,
                numpy=np.__version__,
                updates=0,
                model_calls=0,
            )
        )
    )
