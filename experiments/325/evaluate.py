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
codes = Path("codes.txt").read_text().split()
raw = json.loads(Path("../324/generated.json").read_text())[1]
old = cap & np.array([v.lower() == t[1] for (_, v), t in zip(raw, y)])
s = np.loadtxt("scores.csv", delimiter=",").reshape(len(y), len(codes), 2)
assert np.isfinite(s).all() and (s[:, :, 0] <= s[:, :, 1]).all()
rows = ["arm,exact,currency,rescue,harm,exclusive,distinct,top5_currency"]
for j, name in enumerate(["terminated", "unterminated"]):
    ix = s[:, :, j].argsort(1)[:, ::-1]
    target = np.array([codes.index(v[1].upper()) for v in y])
    c = ix[:, 0] == target
    h = cap & c
    rows.append(
        ",".join(
            map(
                str,
                [
                    name,
                    h.sum(),
                    c.sum(),
                    (h & ~old).sum(),
                    (~h & old).sum(),
                    (h & ~pool).sum(),
                    len(set(ix[:, 0])),
                    (ix[:, :5] == target[:, None]).any(1).sum(),
                ],
            )
        )
    )
    if j == 0:
        delta = h.astype(int) - old
        stats = dict(
            passed=bool(delta.sum() >= 3 and (h & ~pool).sum() >= 2),
            ci95=np.quantile(
                np.random.default_rng(325).choice(delta, (30000, len(y))).mean(1),
                [0.025, 0.975],
            ).tolist(),
        )
for f, v in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(stats, indent=2),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(v)
    assert Path(f).read_text() == v
print(*rows, stats, sep="\n")
