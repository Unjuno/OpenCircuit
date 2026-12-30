from book import *
import sys


def load(root, n):
    root = Path(root)
    tab = {
        tuple(k): parse(v) for k, v in json.loads((root / "decoded.json").read_text())
    }
    x = np.loadtxt(root / "generated.csv", delimiter=",", dtype=int).reshape(
        len(panel()), n, cfg["tokens"]
    )
    return [[tab[tuple(r)] for r in row] for row in x]


e = json.loads(Path("environment.json").read_text())
assert (
    e["updated"] == 0
    and e["frozen"] == json.loads(Path("../70/environment.json").read_text())["frozen"]
)
y = [parse(b + ", " + c) for _, b, c in panel()]
a = load("../322", 5)
b = load(".", 10)
old = np.array([v in row for row, v in zip(a, y)])
p = np.array([[s == v for s in row] for row, v in zip(b, y)])
rows = ["arm,exact,capital,currency,new_vs_smol,distinct"]
for i, name in enumerate(
    "14 31 70 pair triple scaled14 scaled31 scaled70 scaled_pair scaled_triple".split()
):
    col = [r[i] for r in b]
    fields = [sum(len(s) > k and s[k] == v[k] for s, v in zip(col, y)) for k in [0, 1]]
    rows.append(
        ",".join(
            map(
                str,
                [name, p[:, i].sum(), *fields, (p[:, i] & ~old).sum(), len(set(col))],
            )
        )
    )
add = int((p.any(1) & ~old).sum())
stats = dict(extra=add, passed=add >= 2, oracle=int(p.any(1).sum()))
for f, s in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(stats, indent=2),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(*rows, stats, sep="\n")
