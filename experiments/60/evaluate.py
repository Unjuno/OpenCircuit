from pathlib import Path
import sys, csv, io, json
import numpy as np


def main():
    cfg = json.loads(Path("config.yaml").read_text())
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../11/environment.json").read_text())[
            "frozen_before_and_after"
        ]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1)
    assert (
        a.shape == (512, 10)
        and np.isfinite(a).all()
        and np.isin(a[:, :5], [0, 1]).all()
    )
    a = a.reshape(4, 64, 2, 10)
    h = a[:, :, :, :5].astype(bool)
    n = a[:, :, :, 5:]
    effect = n[:, :, :, 0] - n[:, :, :, 3]
    rng = np.random.default_rng(cfg["seed"])
    idx = (rng.integers(8, size=(20000, 4, 8)) + 8 * np.arange(4)[:, None]).reshape(
        -1, 32
    )
    stats = {}
    for k, d in [
        ("repeat", effect[:, :, 0]),
        ("interaction", effect[:, :, 0] - effect[:, :, 1]),
        ("control", n[:, :, 0, 4] - n[:, :, 0, 3]),
    ]:
        blocks = d.reshape(32, 8).mean(1)
        stats[k] = dict(
            mean=float(d.mean()),
            ci=np.quantile(blocks[idx].mean(1), [0.025 / 3, 1 - 0.025 / 3]).tolist(),
            books=d.mean(1).tolist(),
        )
    out = dict(contrasts=stats, passed=min(z["ci"][0] for z in stats.values()) > 0)
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow("condition path hits nll self_gains self_harms".split())
    for i, name in enumerate(["repeat", "following"]):
        y = h[:, :, i, 3]
        for j, k in enumerate(["14m", "31m", "mean", "self", "control"]):
            b = h[:, :, i, j]
            w.writerow(
                [name, k, b.sum(), n[:, :, i, j].mean(), (y & ~b).sum(), (~y & b).sum()]
            )
    if "--save" in sys.argv:
        Path("summary.json").write_text(json.dumps(out, indent=2))
        Path("results.csv").write_text(f.getvalue())
    assert json.loads(Path("summary.json").read_text()) == out
    assert Path("results.csv").read_text() == f.getvalue()
    print(out)


if __name__ == "__main__":
    main()
