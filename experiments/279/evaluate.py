import numpy as np, json, sys
from pathlib import Path


def main():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][1:]
    )
    x = np.loadtxt("tables.csv", delimiter=",", dtype=int).reshape(96, 2, 30)
    y = x[:, :, None, None, -3:]
    p = np.loadtxt("generated.csv", delimiter=",", dtype=int).reshape(96, 2, 2, 2, 3)
    h = (p == y).all(-1)
    rows = ["slot,arm,plain,prefixed,rescue,harm,output_changed"]
    draws = np.random.default_rng(279).integers(96, size=(30000, 96))
    stats = {}
    for j, name in enumerate(["mean", "scaled"]):
        for i in range(2):
            a, b = h[:, i, :, j].T
            rows.append(
                ",".join(
                    map(
                        str,
                        [
                            i + 1,
                            name,
                            a.sum(),
                            b.sum(),
                            (b & ~a).sum(),
                            (a & ~b).sum(),
                            (p[:, i, 0, j] != p[:, i, 1, j]).any(1).sum(),
                        ],
                    )
                )
            )
        d = h[:, :, 1, j].astype(int) - h[:, :, 0, j]
        effects = np.column_stack([d[:, 0], d[:, 0] - d[:, 1]])
        ci = np.quantile(effects[draws].mean(1), [0.0125, 0.9875], axis=0)
        stats[name] = dict(
            gain_and_interaction=effects.mean(0).tolist(), bounds=ci.T.tolist()
        )
        if j == 1:
            stats["passed"] = bool((ci[0] > 0).all())
    for f, s in {
        "summary.json": json.dumps(stats, indent=2),
        "results.csv": "\n".join(rows) + "\n",
    }.items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
    print(*rows, stats, sep="\n")


if __name__ == "__main__":
    main()
