import numpy as np, json, sys
from pathlib import Path


def main():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][1:]
    )
    y = np.loadtxt("tables.csv", delimiter=",", dtype=int)[:, 26:].reshape(96, 4, 1, 3)
    p = np.loadtxt("generated.csv", delimiter=",", dtype=int).reshape(96, 4, 9, 3)
    h = (p == y).all(3)
    names = "31 70 mean scaled31 scaled70 scaled_mean attention matched uniform".split()
    rows = [
        "arm,first,second,third,last,total,complete,constant_incorrect,triple_repeat,last_minus_first"
    ]
    for i, name in enumerate(names):
        a = h[:, :, i]
        v = p[:, :, i]
        const = (v == v[:, :1]).all((1, 2))
        counts = a.sum(0)
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        *counts,
                        a.sum(),
                        a.all(1).sum(),
                        (const & ~a.any(1)).sum(),
                        (v == v[:, :, :1]).all(2).sum(),
                        counts[-1] - counts[0],
                    ],
                )
            )
        )
    draws = np.random.default_rng(278).integers(96, size=(30000, 96))
    ci = {}
    for i in [2, 3, 4]:
        d = h[:, :, 5].all(1).astype(int) - h[:, :, i].all(1)
        ci[names[i]] = np.quantile(
            d[draws].mean(1), [0.025 / 3, 1 - 0.025 / 3]
        ).tolist()
    stats = dict(
        passed=bool(
            (h[:, :, 5].sum(0) > h[:, :, 2].sum(0)).all()
            and min(v[0] for v in ci.values()) > 0
        ),
        complete_delta_ci=ci,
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
