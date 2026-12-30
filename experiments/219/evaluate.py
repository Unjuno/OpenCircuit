import numpy as np
import sys, json
from pathlib import Path
from run import select


def report():
    lock = json.loads(Path("lock.json").read_text())
    grad = np.loadtxt("gradient.csv", delimiter=",")
    assert lock == select(grad)
    env = [
        json.loads(Path(k + "_environment.json").read_text()) for k in ("train", "val")
    ]
    assert all(
        e["frozen"] == json.loads(Path("../215/smol.json").read_text())["frozen"]
        and e["updated"] == 0
        for e in env
    )
    train = np.loadtxt("train.csv", delimiter=",", dtype=int)
    val = np.loadtxt("val.csv", delimiter=",", dtype=int)
    assert train.shape == (128, 12) and val.shape == (192, 18)
    assert (
        (train[:, :4] == train[:, 6:10]).all(1) & (np.arange(128) % 4 != 0)
    ).sum() == env[0]["eligible"]
    rows = [
        "split,policy,prefix,lookup,cross,balanced,rescue,harm,first_month_errors,last_month_errors"
    ]
    hits = []
    for split, x in [("train", train), ("val", val)]:
        prefix = (x[:, :4] == x[:, 6:10]).all(1)
        for j, k in enumerate(
            ["intact"]
            if split == "train"
            else ["intact", "selected", "opposite", "random"]
        ):
            first = prefix & (x[:, 4] == x[:, 10 + 2 * j])
            y = first & (x[:, 5] == x[:, 11 + 2 * j])
            if j == 0:
                base = y
            a = int(y[::4].sum())
            b = int(y.sum() - a)
            if split == "val":
                hits.append(y)
            rows.append(
                ",".join(
                    map(
                        str,
                        [
                            split,
                            k,
                            prefix.sum(),
                            a,
                            b,
                            (3 * a + b) / (len(y) * 1.5),
                            (y & ~base).sum(),
                            (base & ~y).sum(),
                            (prefix & ~first).sum(),
                            (first & ~y).sum(),
                        ],
                    )
                )
            )
    counts = np.array([[v[::4].sum(), v.reshape(-1, 4)[:, 1:].sum()] for v in hits])
    passed = (
        counts[1, 1] >= counts[0, 1] + 3
        and counts[1, 0] >= counts[0, 0] - 1
        and counts[1, 1] > max(counts[2:, 1])
    )
    d = hits[1].astype(int).reshape(-1, 4) - hits[0].reshape(-1, 4)
    z = (d[:, 0] + d[:, 1:].mean(1)) / 2
    ci = np.quantile(
        z[np.random.default_rng(21902).integers(48, size=(20000, 48))].mean(1),
        [0.025, 0.975],
    )
    output = dict(
        advance=bool(passed),
        layer=lock[1][0] // 9,
        head=lock[1][0] % 9,
        scale=lock[1][1],
        balanced_delta=z.mean(),
        descriptive_95=ci.tolist(),
    )
    return "\n".join(rows) + "\n", json.dumps(output, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
