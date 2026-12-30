import sys
from pathlib import Path
from contextlib import chdir

sys.path.insert(0, str(Path("../317").resolve()))
with chdir("../317"):
    from book import *


def load(path, n):
    root = Path(path)
    raw = np.loadtxt(root / "generated.csv", delimiter=",", dtype=int).reshape(40, n, 8)
    table = {
        tuple(r): parse(s) for r, s in json.loads((root / "decoded.json").read_text())
    }
    return np.array([[table[tuple(r)] for r in row] for row in raw])


a = load("../314", 5)
b = load(".", 3)
np.testing.assert_equal(a[:, 1], b[:, 0])
e = json.loads(Path("environment.json").read_text())
assert (
    e["updated"] == 0
    and e["frozen"] == json.loads(Path("../27/environment.json").read_text())["frozen"]
)
y = np.array([f"{u}, {v}" for _, u, v in panel()])
repeat = np.array([u == v for _, u, v in panel()])
p = np.column_stack([a[:, :3], b[:, 1:]]) == y[:, None]
rows = ["arm,exact,rescue,harm,exclusive,correct_repeat_loss"]
for name, h in zip("base instruct mean selected random".split(), p.T):
    rows.append(
        ",".join(
            map(
                str,
                [
                    name,
                    h.sum(),
                    (h & ~p[:, 1]).sum(),
                    (~h & p[:, 1]).sum(),
                    (h & ~p[:, :3].any(1)).sum(),
                    (~h & p[:, 1] & repeat).sum(),
                ],
            )
        )
    )
h = p[:, 3]
ci = {}
for i in [0, 1, 2, 4]:
    ci[str(i)] = np.quantile(
        np.random.default_rng(318).choice(h.astype(int) - p[:, i], (30000, 40)).mean(1),
        [0.025, 0.975],
    ).tolist()
stats = dict(
    passed=bool(
        h.sum() > max(p[:, [0, 1, 2, 4]].sum(0)) and (h & ~p[:, :3].any(1)).sum() >= 2
    ),
    ci95=ci,
)
for f, s in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(stats, indent=2),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(*rows, stats, sep="\n")
