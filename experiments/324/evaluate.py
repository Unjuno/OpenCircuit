from book import *
import sys

e = json.loads(Path("environment.json").read_text())
assert (
    e["updated"] == 0
    and e["frozen"] == json.loads(Path("../27/environment.json").read_text())["frozen"]
)
root = Path("../322")
a = np.loadtxt(root / "generated.csv", delimiter=",", dtype=int).reshape(
    len(panel()), 5, 12
)
table = {tuple(r): parse(s) for r, s in json.loads((root / "decoded.json").read_text())}
pred = [[table[tuple(r)] for r in row] for row in a]
y = [parse(b + ", " + c) for _, b, c in panel()]
pool = np.array([v in row[:3] for v, row in zip(y, pred)])
base = np.array([v == row[0] for v, row in zip(y, pred)])
cap = np.array([v[0] == row[0][0] for v, row in zip(y, pred)])
codes = set(Path("codes.txt").read_text().split())
rows = ["arm,exact,currency,valid,rescue,harm,exclusive,distinct_codes"]
out = json.loads(Path("generated.json").read_text())
values = [[row[0][1].upper() for row in pred]] + [
    [v for r, v in block] for block in out
]
scores = []
for name, col in zip(["free", "alphabet", "inventory"], values):
    assert len(col) == len(panel())
    c = np.array([s.lower() == v[1] for s, v in zip(col, y)])
    p = cap & c
    scores.append(p)
    rows.append(
        ",".join(
            map(
                str,
                [
                    name,
                    p.sum(),
                    c.sum(),
                    sum(s in codes for s in col),
                    (p & ~base).sum(),
                    (~p & base).sum(),
                    (p & ~pool).sum(),
                    len(set(col)),
                ],
            )
        )
    )
assert np.array_equal(scores[0], base) and set(values[-1]) <= codes
stats = dict(
    passed=bool(
        p.sum() >= max(v.sum() for v in scores[:2]) + 3 and (p & ~pool).sum() >= 2
    ),
    ci95=[
        np.quantile(
            np.random.default_rng(324)
            .choice(p.astype(int) - v, (30000, len(p)))
            .mean(1),
            [0.025, 0.975],
        ).tolist()
        for v in scores[:2]
    ],
)
for f, s in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(stats, indent=2),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(*rows, stats, sep="\n")
