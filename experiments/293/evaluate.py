import numpy as np, json, sys
from pathlib import Path


def load():
    e = json.loads(Path("environment.json").read_text())
    assert (
        e["updated"] == 0
        and e["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"]
    )
    y = np.loadtxt("tables.csv", delimiter=",", dtype=int)[:, 12:]
    p = np.loadtxt("generated.csv", delimiter=",", dtype=int).reshape(len(y), 10, 4)
    return p, y, (p == y[:, None]).all(2)


def main():
    p, y, h = load()
    a = h[:, 8]
    rows = [
        "arm,hits,first,gain_vs_scaled_pair,harm_vs_scaled_pair,repeat,offset0,offset1,offset2,offset3,offset4"
    ]
    for j, name in enumerate(
        "14 31 70 pair triple scaled14 scaled31 scaled70 scaled_pair scaled_triple".split()
    ):
        v = h[:, j]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        v.sum(),
                        (p[:, j, 0] == y[:, 0]).sum(),
                        (v & ~a).sum(),
                        (~v & a).sum(),
                        (p[:, j] == p[:, j, :1]).all(1).sum(),
                        *v.reshape(-1, 5).sum(0),
                    ],
                )
            )
        )
    rescue = h[:, 5] & ~a
    unique = rescue & ~h[:, 6:8].any(1)
    draws = np.random.default_rng(293).integers(len(a), size=(20000, len(a)))
    stats = dict(
        route=bool(rescue.sum() >= 8 and unique.sum() >= 4),
        unique=int(unique.sum()),
        rescue=int(rescue.sum()),
        oracle=int((h[:, 5] | a).sum()),
        scaled_pair_minus_intact95=np.quantile(
            (a.astype(int) - h[:, 3])[draws].mean(1), [0.025, 0.975]
        ).tolist(),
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
