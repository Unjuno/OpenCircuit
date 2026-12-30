from design import draws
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


a = load("../318", 3)
b = load(".", 10)
e = json.loads(Path("environment.json").read_text())
assert (
    e["updated"] == 0
    and e["frozen"] == json.loads(Path("../27/environment.json").read_text())["frozen"]
)
y = np.array([f"{u}, {v}" for _, u, v in panel()])
base, selected = (a[:, :2] == y[:, None]).T
p = b == y[:, None]
seeds = json.loads(Path("config.yaml").read_text())["seeds"]
rows = ["seed,exact,rescue,harm,shared_rescue,heads"]
for seed, h, heads in zip(seeds, p.T, draws()):
    rows.append(
        ",".join(
            map(
                str,
                [
                    seed,
                    h.sum(),
                    (h & ~base).sum(),
                    (~h & base).sum(),
                    (h & ~base & selected).sum(),
                    " ".join(map(str, heads)),
                ],
            )
        )
    )
scores = p.sum(0)
stats = dict(
    selected=int(selected.sum()),
    mean=float(scores.mean()),
    sd=float(scores.std(ddof=1)),
    median=float(np.median(scores)),
    range=[int(scores.min()), int(scores.max())],
    fraction_beaten=float((scores < selected.sum()).mean()),
    passed=bool(selected.sum() > scores.max()),
    selected_only=int((selected & ~base & ~p.any(1)).sum()),
)
for f, s in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(stats, indent=2),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(*rows, stats, sep="\n")
