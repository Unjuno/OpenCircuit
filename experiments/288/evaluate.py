from design import *
import sys

e = json.loads(Path("environment.json").read_text())
assert (
    e["updated"] == 0
    and e["frozen"]
    == json.loads(Path("../70/environment.json").read_text())["frozen"][:1]
)
x = np.loadtxt("metrics0.csv", delimiter=",").reshape(128, 25, 3, 2)
d = x[:, 1:].mean(2) - x[:, :1].mean(2)


def top(a):
    return np.argsort(-a[:, :, 0].mean(0), kind="stable")[:2].tolist()


ids = top(d)
a, b = top(d[:64]), top(d[64:])
stats = dict(
    heads=ids,
    early=a,
    late=b,
    passed=bool(ids[0] in a and ids[0] in b and d[:, ids[1], 0].mean() > 0),
)
rows = ["head,margin_gain,nll_change,accuracy"] + [
    f"{j},{r[0]},{r[1]},{(x[:, j + 1, :, 0] > 0).mean()}"
    for j, r in enumerate(d.mean(0))
]
for f, s in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(stats, indent=2),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(stats)
