import json, sys, csv, io
from pathlib import Path
import numpy as np


def main():
    c = json.loads(Path("config.yaml").read_text())
    src = json.loads(Path("../65/config.yaml").read_text())
    a = np.loadtxt("../65/audit.csv", delimiter=",", skiprows=1).reshape(6, 16, 16, 7)
    q = np.loadtxt("choices.csv", skiprows=1, dtype=int).reshape(6, 16, 16).astype(bool)
    for x, row in zip(a.reshape(-1, 16, 7), q.reshape(-1, 16)):
        assert sorted(np.flatnonzero(row)) == sorted(
            sorted(range(16), key=lambda i: -abs(x[i, 6]))[:4]
        )
    rng = np.random.default_rng(c["seed"])
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "later earlier book fraction lower upper anchor_hits selected_hits joint_hits rescues harms".split()
    )
    count = 0
    for i, mask in enumerate(q):
        u, z, b, d, h, y, p = a[i].transpose(2, 0, 1)
        mag = abs(y - b - d + z)
        fraction = mag[mask].sum() / mag.sum()
        diff = (mag * (mask - 0.25)).mean(1)
        idx = rng.integers(16, size=(c["draws"], 16))
        lo, hi = np.quantile(diff[idx].mean(1), [0.025 / 6, 1 - 0.025 / 6])
        if fraction > 0.25 and lo > 0:
            count += 1
        selected = np.where(mask, h, u)
        w.writerow(
            [
                *src["pairs"][i // 2],
                src["books"][i % 2],
                fraction,
                lo,
                hi,
                int(u.sum()),
                int(selected.sum()),
                int(h.sum()),
                (selected > u).sum(),
                (selected < u).sum(),
            ]
        )
    out = dict(positive_adjusted=count, passed=count == 6)
    if "--save" in sys.argv:
        Path("summary.json").write_text(json.dumps(out, indent=2))
        Path("results.csv").write_text(f.getvalue())
    assert json.loads(Path("summary.json").read_text()) == out
    assert Path("results.csv").read_text() == f.getvalue()
    print(out)


if __name__ == "__main__":
    main()
