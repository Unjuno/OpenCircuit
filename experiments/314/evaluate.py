from book import *
import sys

e = json.loads(Path("environment.json").read_text())
assert (
    e["updated"] == 0
    and e["frozen"] == json.loads(Path("../27/environment.json").read_text())["frozen"]
)
data = np.loadtxt("generated.csv", delimiter=",", dtype=int).reshape(
    len(panel()), 5, cfg["tokens"]
)
table = {tuple(k): parse(v) for k, v in json.loads(Path("decoded.json").read_text())}
pred = np.array(
    [
        [table[tuple(r)] for r in row] + [f"{a}, {a}"]
        for row, (a, b, c) in zip(data, panel())
    ]
)
target = np.array([f"{b}, {c}" for a, b, c in panel()])
p = pred == target[:, None]
rows = ["arm,exact,rescue,harm,exclusive_vs_intact_mean,distinct,correct_past"]
eligible = []
for j, name in enumerate(
    "base instruct mean base_then_instruct instruct_then_base copy".split()
):
    a = p[:, j]
    excl = (a & ~p[:, :3].any(1)).sum()
    past = sum(s.split(",")[0] == b for s, (_, b, _) in zip(pred[:, j], panel()))
    rows.append(
        ",".join(
            map(
                str,
                [
                    name,
                    a.sum(),
                    (a & ~p[:, 0]).sum(),
                    (~a & p[:, 0]).sum(),
                    excl,
                    len(set(pred[:, j])),
                    past,
                ],
            )
        )
    )
    if j in [3, 4] and excl >= 2 and a.sum() > p[:, :3].sum(0).max():
        eligible.append(name)
unique = [int((p[:, i] & ~p[:, 1 - i]).sum()) for i in [0, 1]]
stats = dict(
    eligible=eligible,
    intact_unique=unique,
    extract=min(unique) >= 3,
    oracle=int(p[:, :5].any(1).sum()),
)
for f, v in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(stats, indent=2),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(v)
    assert Path(f).read_text() == v
print(*rows, stats, sep="\n")
