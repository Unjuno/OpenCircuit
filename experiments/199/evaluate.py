import json, sys
from pathlib import Path
import numpy as np


def hits(x):
    return (x[:, :2] == x[:, 3:5]).all(1)[:, None] & (x[:, 2, None] == x[:, 5:8])


def report():
    env = json.loads(Path("train_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][:1]
    )
    x = np.loadtxt("train_compact.csv", delimiter=",")
    assert x.shape == (960, 81) and not (x[:, 8] == 6).any()
    h = hits(x).reshape(240, 4, 3).astype(int)
    rows = ["task,method,hits,total,rescue_vs_intact,harm_vs_intact"]
    out = {}
    draws = np.random.default_rng(19902).integers(240, size=(20000, 240))
    for label, y in [("lookup", h[:, :1]), ("cross", h[:, 1:])]:
        for i, name in enumerate(["intact", "mask6", "random"]):
            d = y[:, :, i] - y[:, :, 0]
            rows.append(
                ",".join(
                    map(
                        str,
                        [
                            label,
                            name,
                            y[:, :, i].sum(),
                            len(d.ravel()),
                            (d > 0).sum(),
                            (d < 0).sum(),
                        ],
                    )
                )
            )
        gain = (y[:, :, 1] - y[:, :, 0]).mean(1)
        out[label] = [gain.mean(), *np.quantile(gain[draws].mean(1), [0.0125, 0.9875])]
    out["balanced"] = (0.5 * (h[:, 0].mean(0) + h[:, 1:].mean((0, 1)))).tolist()
    out["passes"] = bool(out["lookup"][1] >= 0 and out["cross"][1] > 0)
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
