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


sys.path.insert(0, str(Path(".").resolve()))
from run import audit

cfg = json.loads(Path("config.yaml").read_text())
x = load("../314", 5)
b = np.column_stack([load("../318", 3), load("../319", 10)])
target = np.array([f"{u}, {v}" for _, u, v in panel()])
past = np.array([u for _, u, v in panel()])
field = np.array([[s.split(",")[0] for s in row] for row in b])
assert (field == field[:, 0:1]).all()
assert (x[:, 1] == b[:, 0]).all()
rows = ["paths,ceiling,exclusive,miss_past,miss_downstream,union"]
for n in range(1, b.shape[1] + 1):
    a = audit(
        b[:, :n] == target[:, None], x[:, :3] == target[:, None], field[:, 0] == past
    )
    rows.append(",".join(map(str, [n, *a])))
stats = dict(eligible=a[0] >= cfg["min_coverage"] and a[1] >= cfg["min_exclusive"])
for f, s in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(stats, indent=2),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(*rows, stats, sep="\n")
