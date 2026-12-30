import numpy as np, sys, json
from pathlib import Path

x = np.loadtxt("audit.csv", delimiter=",", dtype=int)
assert x.shape == (180, 6)
assert {(n, j, k) for i, n, j, k, v, w in x} == {
    (n, j, k) for n in (28, 29, 30) for j in range(5) for k in range(12)
}
e = json.loads(Path("environment.json").read_text())
assert (
    e["updated"] == 0
    and e["frozen"] == json.loads(Path("../328/environment.json").read_text())["frozen"]
)
raw = np.loadtxt("../328/generated.csv", delimiter=",", dtype=int).reshape(36, 5, 12)
np.testing.assert_equal(x[:, 4], raw[x[:, 0], x[:, 2], x[:, 3]])
rows = ["length,matches,total"]
for n in [28, 29, 30]:
    z = x[x[:, 1] == n]
    rows.append(f"{n},{(z[:, 4] == z[:, 5]).sum()},{len(z)}")
stats = dict(passed=bool((x[:, 4] == x[:, 5]).all()))
for f, s in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(stats, indent=2),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(*rows, stats, sep="\n")
