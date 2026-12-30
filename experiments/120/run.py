from pathlib import Path
import numpy as np
import json

cfg = json.loads(Path("config.yaml").read_text())


def opportunity(a):
    old = a[:, :3].any(1)
    added = ~old & a[:, 3:5].any(1)
    return old, added


def report():
    rng = np.random.default_rng(cfg["seed"])
    draws = rng.integers(12, size=(cfg["draws"], 12))
    lines = ["phase,condition,n,baseline_union,new,lo,hi"]
    out = {}
    for phase, n in [(117, 48), (119, 36)]:
        a = np.loadtxt(f"../{phase}/audit.csv", delimiter=",", skiprows=1)
        assert a.shape == (3 * n, 14)
        for k, label in [(0, "valid"), (2, "selected")]:
            x = a[k::3]
            old, added = opportunity(x)
            rates = added.reshape(12, -1).mean(1)
            lo, hi = np.quantile(rates[draws].mean(1), [0.00625, 0.99375])
            lines.append(
                ",".join(map(str, [phase, label, n, old.sum(), added.sum(), lo, hi]))
            )
            if phase == 119:
                high = x[:, 13].astype("f") > np.float32(
                    json.loads(Path("../97/summary.json").read_text())["threshold"]
                )

                def select(j):
                    return x[np.arange(n), high.astype(int) + j].astype(bool)

                s, r, c, d = map(select, [0, 3, 5, 8])
                out[label] = dict(
                    rescued=int((~s & r).sum()),
                    lost=int((s & ~r).sum()),
                    removed_display_match=int((c & ~d).sum()),
                    added_display_match=int((~c & d).sum()),
                )
    return {
        "results.csv": "\n".join(lines) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        Path(f).write_text(s)
