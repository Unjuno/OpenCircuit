from design import select, np
import json, sys
from pathlib import Path

a = np.loadtxt("gradient.csv", delimiter=",")
e = json.loads(Path("environment.json").read_text())
assert (
    e["updated"] == 0
    and e["frozen"] == json.loads(Path("../27/environment.json").read_text())["frozen"]
)
np.testing.assert_allclose(*e["check"], rtol=0.03, atol=0.002)
np.testing.assert_equal(a[:, 0], [7, 12] * 6)
g = a[:, 2:]
lock = select(g.sum(0))
assert lock == json.loads(Path("lock.json").read_text())
columns = [
    g.sum(0),
    g[::2].sum(0),
    g[1::2].sum(0),
    g.reshape(3, 2, 2, 270)[:, 0].sum((0, 1)),
    g.reshape(3, 2, 2, 270)[:, 1].sum((0, 1)),
]
rows = ["head,total,days,months,comma,bar"]
for j, v in enumerate(zip(*columns)):
    rows.append(",".join(map(str, [j, *v])))
stats = dict(
    passed=bool(max(columns[0][lock["selected"]]) < 0),
    nll=float(a[:, 1].sum() / 342),
    overlap=[
        len(set(lock["selected"]) & set(select(c)["selected"])) for c in columns[1:]
    ],
    directional={k: float(columns[0][ids].sum() / 342) for k, ids in lock.items()},
)
for f, s in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(stats, indent=2),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(lock, stats)
