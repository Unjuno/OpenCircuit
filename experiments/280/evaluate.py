from pathlib import Path
import numpy as np, json, sys


def outcomes():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][1:]
    )
    y = np.loadtxt("../268/tables.csv", delimiter=",", dtype=int)[:, 26:]
    p = np.loadtxt("generated.csv", delimiter=",", dtype=int).reshape(128, 9, 3)
    old = np.loadtxt("../276/generated.csv", delimiter=",", dtype=int).reshape(
        128, 8, 3
    )
    np.testing.assert_equal(p[:, :2], old[:, [2, 5]])
    return (p == y[:, None]).all(2), (p == p[:, :, :1]).all(2)


def main():
    h, r = outcomes()
    c = h.sum(0)
    best = int(c.argmax())
    oracle = int(h.any(1).sum())
    rows = [
        "scale31,scale70,hits,gain_vs_default,loss_vs_default,repeated,slot0,slot1,slot2,slot3"
    ]
    for i, pair in enumerate(json.loads(Path("config.yaml").read_text())["arms"]):
        a = h[:, i]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        *pair,
                        c[i],
                        (a & ~h[:, 1]).sum(),
                        (~a & h[:, 1]).sum(),
                        r[:, i].sum(),
                        *a.reshape(-1, 4).sum(0),
                    ],
                )
            )
        )
    d = h[:, best].astype(int) - h[:, 1]
    draws = np.random.default_rng(280).integers(128, size=(20000, 128))
    stats = dict(
        best=best,
        oracle=oracle,
        route=bool(oracle >= 8 + c[best]),
        advance=bool(c[best] >= 5 + c[1] and r[:, best].sum() <= 4 + r[:, 1].sum()),
        best_minus_default95=np.quantile(d[draws].mean(1), [0.025, 0.975]).tolist(),
    )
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
