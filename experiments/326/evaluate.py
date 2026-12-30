import sys, json
from pathlib import Path
from contextlib import chdir
from run import contrast, np

settings = json.loads(Path("config.yaml").read_text())
root = Path("../" + str(settings["source"]))
sys.path.insert(0, str(root.resolve()))
with chdir(root):
    from book import panel, parse
oldroot = Path("../322")
a = np.loadtxt(oldroot / "generated.csv", delimiter=",", dtype=int).reshape(
    len(panel()), 5, 12
)
table = {
    tuple(r): parse(s) for r, s in json.loads((oldroot / "decoded.json").read_text())
}
pred = [[table[tuple(r)] for r in row] for row in a]
y = [parse(b + ", " + c) for _, b, c in panel()]
pool = np.array([v in row[:3] for v, row in zip(y, pred)])
base = np.array([v == row[0] for v, row in zip(y, pred)])
cap = np.array([v[0] == row[0][0] for v, row in zip(y, pred)])
codes = (root / "codes.txt").read_text().split()
scores = np.loadtxt(root / "scores.csv", delimiter=",").reshape(len(y), len(codes), 2)[
    :, :, 0
]
ix = np.array([codes.index(v[1].upper()) for v in y])
p = cap & (scores.argmax(1) == ix)
g = json.loads(Path("../324/generated.json").read_text())[1]
greedy = sum(m and s.lower() == v[1] for m, (_, s), v in zip(cap, g, y))
rows = ["arm,exact,currency,rescue,harm,exclusive,distinct,top5_currency"]
for name, z in zip(["raw", "arithmetic", "geometric"], [scores, *contrast(scores)]):
    order = z.argsort(1)[:, ::-1]
    c = order[:, 0] == ix
    h = c & cap
    rows.append(
        ",".join(
            map(
                str,
                [
                    name,
                    h.sum(),
                    c.sum(),
                    (h & ~p).sum(),
                    (~h & p).sum(),
                    (h & ~pool).sum(),
                    len(set(order[:, 0])),
                    (order[:, :5] == ix[:, None]).any(1).sum(),
                ],
            )
        )
    )
    if name == "arithmetic":
        d = h.astype(int) - p
        stats = dict(
            passed=bool(
                d.sum() >= settings["threshold"]
                and (h & ~pool).sum() >= 2
                and h.sum() > greedy
            ),
            conditional_ci95=np.quantile(
                np.random.default_rng(326).choice(d, (30000, len(d))).mean(1),
                [0.025, 0.975],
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
