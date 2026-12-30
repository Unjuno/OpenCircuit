from book import *
import sys


def evaluate():
    e = json.loads(Path("environment.json").read_text())
    assert (
        e["updated"] == 0
        and e["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    x = np.loadtxt("generated.csv", delimiter=",", dtype=int).reshape(
        len(panel()), 5, cfg["tokens"]
    )
    tab = {tuple(k): parse(v) for k, v in json.loads(Path("decoded.json").read_text())}
    pred = [[tab[tuple(r)] for r in row] + [parse(", ".join(data[0][1:]))] for row in x]
    target = [parse(b + ", " + c) for _, b, c in panel()]
    p = np.array([[s == y for s in row] for row, y in zip(pred, target)])
    rows = ["arm,exact,capital,currency,rescue,harm,exclusive,distinct,malformed"]
    eligible = []
    for j, name in enumerate(
        "base instruct mean base_then_instruct instruct_then_base constant".split()
    ):
        a = p[:, j]
        exc = (a & ~p[:, :3].any(1)).sum()
        if j in [3, 4] and exc >= 2 and a.sum() > p[:, :3].sum(0).max():
            eligible.append(name)
        col = [row[j] for row in pred]
        fields = [
            sum(len(s) > k and s[k] == y[k] for s, y in zip(col, target))
            for k in [0, 1]
        ]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        a.sum(),
                        *fields,
                        (a & ~p[:, 0]).sum(),
                        (~a & p[:, 0]).sum(),
                        exc,
                        len(set(col)),
                        sum(len(s) != 2 for s in col),
                    ],
                )
            )
        )
    stats = dict(
        eligible=eligible, oracle=int(p[:, :5].any(1).sum()), ci95_vs_controls={}
    )
    for j in [3, 4]:
        stats["ci95_vs_controls"][j] = [
            np.quantile(
                np.random.default_rng(322)
                .choice(p[:, j].astype(int) - p[:, i], (30000, len(p)))
                .mean(1),
                [0.025, 0.975],
            ).tolist()
            for i in range(3)
        ]
    for f, s in {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(stats, indent=2),
    }.items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
    print(*rows, stats, sep="\n")


if __name__ == "__main__":
    evaluate()
