from book import *
from design import select
import sys

a = np.loadtxt("gradient.csv", delimiter=",")
assert a.shape == (40, 271)
g = a[:, 1:].astype(np.float32)
groups = a[:, 0]
lock = select(g, groups)
assert lock == json.loads(Path("lock.json").read_text())
e = json.loads(Path("environment.json").read_text())
assert (
    e["frozen"] == json.loads(Path("../27/environment.json").read_text())["frozen"]
    and e["updated"] == 0
)
np.testing.assert_allclose(*e["check"], rtol=0.03, atol=0.002)
rows = [
    "head,wrong_repeat_nll_derivative,correct_repeat_nll_derivative,selected,random"
]
for i, (x, y) in enumerate(zip(g[groups == 1].mean(0), g[groups == 2].mean(0))):
    rows.append(
        f"{i},{x:.8g},{y:.8g},{int(i in lock['selected'])},{int(i in lock['random'])}"
    )
stats = dict(
    passed=lock["minimum"] > 0, overlap=lock["overlap"], tradeoff=lock["overlap"] >= 2
)
for f, s in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(stats, indent=2),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(stats)
