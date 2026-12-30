from pathlib import Path
import json, sys, numpy as np


def load():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][1:]
    )
    y = np.loadtxt("../268/tables.csv", delimiter=",", dtype=int)[:, 26:]
    p = np.loadtxt("generated.csv", delimiter=",", dtype=int).reshape(128, 4, 3)
    z = np.loadtxt("logp.csv", delimiter=",").reshape(p.shape)
    assert np.isfinite(z).all() and z.max() <= 0
    prior = np.loadtxt("../280/generated.csv", delimiter=",", dtype=int).reshape(
        128, 9, 3
    )
    np.testing.assert_equal(p[:, :2], prior[:, [0, 4]])
    return (p == y[:, None]).all(2), p, z


def main():
    h, p, z = load()
    cfg = json.loads(Path("config.yaml").read_text())
    oracle = h.any(1)
    gap = int(oracle.sum() - h.sum(0).max())
    rows = [
        "arm,hits,rescue_vs_margin,harm_vs_margin,slot0,slot1,slot2,slot3,unique0,unique1,unique2,unique3"
    ]
    for i, name in enumerate(cfg["arms"]):
        a = h[:, i]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        a.sum(),
                        (a & ~h[:, 1]).sum(),
                        (~a & h[:, 1]).sum(),
                        *a.reshape(-1, 4).sum(0),
                        *(a & (h.sum(1) == 1)).reshape(-1, 4).sum(0),
                    ],
                )
            )
        )
    stats = dict(
        oracle=int(oracle.sum()),
        gap=gap,
        route=gap >= cfg["min_extra"],
        oracle_by_slot=oracle.reshape(-1, 4).sum(0).tolist(),
    )
    for f, s in {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(stats, indent=2),
    }.items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
    print(*rows, stats, sep="\n")


if __name__ == "__main__":
    main()
