from run import first, np
import json, sys
from pathlib import Path

cfg = json.loads(Path("config.yaml").read_text())
a, b = [
    np.loadtxt(f"../{i}/generated.csv", delimiter=",", dtype=int).reshape(-1, 7, 7)
    for i in cfg["sources"]
]
rows = ["panel,arm,p1,p2,p3,p4,p5,p6,p7,exact,intact_longer_prefix"]
shares = []
for name, x in zip(["306", "309short", "309long"], [a[2::4], b[:24], b[24:]]):
    p = first(x)
    for i, arm in enumerate("base selected opposite random instruct mean".split()):
        counts = np.bincount(p[:, i], minlength=9)[1:]
        longer = (p[:, [0, 4]].max(1) > p[:, i]).sum()
        rows.append(",".join(map(str, [name, arm, *counts, longer])))
    shares.append(float(counts[2] / max(1, counts[:-1].sum())))
stats = dict(shares=shares, passed=min(shares) >= cfg["threshold"])
for f, s in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(stats, indent=2),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(stats)
