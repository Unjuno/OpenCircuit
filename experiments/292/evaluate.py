import json, sys, numpy as np
from pathlib import Path


def main():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"]
    )
    p = np.loadtxt("generated.csv", delimiter=",", dtype=int).reshape(128, 4, 3)
    old = lambda n: np.loadtxt(
        f"../{n}/generated.csv", delimiter=",", dtype=int
    ).reshape(128, -1, 3)
    np.testing.assert_equal(p[:, 0], old(290)[:, 4])
    np.testing.assert_equal(p[:, 3], old(285)[:, 3])
    y = np.loadtxt("../268/tables.csv", delimiter=",", dtype=int)[:, 26:]
    a, b, c, m = ((p == y[:, None]).all(2)).T
    hits = np.column_stack(
        [
            a,
            b,
            c,
            m,
            a & m,
            a & ~m,
            m & ~a,
            a & ~(b | c | m),
            a | m,
            b | c | m,
            a | b | c | m,
        ]
    )
    rows = [
        "slot,small,medium,large,mean,both,rescue,harm,exclusive,small_or_mean,original_bank,expanded_bank"
    ]
    for k, r in enumerate([hits, *[hits[i::4] for i in range(4)]]):
        rows.append(",".join(map(str, ["all" if k == 0 else k - 1, *r.sum(0)])))
    stats = dict(
        route=bool(
            (a & ~m).sum() >= json.loads(Path("config.yaml").read_text())["threshold"]
        )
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
