import json, numpy as np, sys
from pathlib import Path


def main():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"]
    )
    p = np.loadtxt("generated.csv", delimiter=",", dtype=int).reshape(128, 6, 3)
    y = np.loadtxt("../268/tables.csv", delimiter=",", dtype=int)[:, 26:]
    old = np.loadtxt("../285/generated.csv", delimiter=",", dtype=int).reshape(
        128, 4, 3
    )
    np.testing.assert_equal(p[:, 2], old[:, 3])
    h = (p == y[:, None]).all(2)
    base = h[:, 2]
    rows = [
        "arm,hits,rescue,harm,beyond_union_and_scaled14,oracle,delta_low,delta_high"
    ]
    ok = []
    draws = np.random.default_rng(289).integers(128, size=(20000, 128))
    for j, name in enumerate(json.loads(Path("config.yaml").read_text())["arms"]):
        a = h[:, j]
        new = (a & ~base & ~h[:, 1]).sum()
        ci = np.quantile((a.astype(int) - base)[draws].mean(1), [0.025, 0.975])
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        a.sum(),
                        (a & ~base).sum(),
                        (~a & base).sum(),
                        new,
                        (a | base).sum(),
                        *ci,
                    ],
                )
            )
        )
        if j >= 4 and a.sum() >= base.sum() + 3 and new >= 2:
            ok.append((name, int(a.sum())))
    stats = dict(passed=bool(ok), choice=max(ok, key=lambda x: x[1])[0] if ok else None)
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
