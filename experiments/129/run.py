from pathlib import Path
import json, time, numpy as np


def reflect(x):
    i = x[:, :, 1, None]
    return i + json.loads(Path("config.yaml").read_text())["multiplier"] * (
        x[:, :, 3:] - i
    )


def hits(x):
    return x[:, 0] > x[:, 1:].max(1)


def report():
    rows = ["split,layer,hits,rescue,harm,beyond_hull"]
    summary = {}
    layers = json.loads(Path("../127/config.yaml").read_text())["bank"]
    hull = np.genfromtxt(
        "../128/results.csv", delimiter=",", names=True, dtype=None, encoding="utf8"
    )
    for split in ["dev", "test"]:
        x = np.loadtxt("../127/" + split + ".csv", delimiter=",", skiprows=1).reshape(
            36, 5, 8
        )
        a = hull[hull["split"] == split]
        assert np.array_equal(a["index"], np.arange(36))
        missed = a["expanded"] < 0
        assert not hits(x)[missed].any()
        ref = hits(x)[:, 1]
        win = hits(reflect(x))
        for layer, w in zip(layers, win.T):
            rows.append(
                ",".join(
                    map(
                        str,
                        [
                            split,
                            layer,
                            w.sum(),
                            (w & ~ref).sum(),
                            (~w & ref).sum(),
                            (w & missed).sum(),
                        ],
                    )
                )
            )
        summary[split] = int(win[missed].any(1).sum())
    summary["passes"] = all(v > 0 for v in summary.values())
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(summary, indent=2) + "\n",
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
                model_calls=0,
                updates=0,
            )
        )
    )
