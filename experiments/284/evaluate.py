from run import *
import sys, runpy
import os

os.chdir("../283")
h, p, z = runpy.run_path("evaluate.py")["load"]()
os.chdir("../284")
cfg = json.loads(Path("config.yaml").read_text())
order = cfg["priority"]
x = np.loadtxt("../268/tables.csv", delimiter=",", dtype=int)[:, :26]
slots = (x[:, :24].reshape(-1, 4, 6)[:, :, :2] == x[:, None, -2:]).all(2).argmax(1)
idx = np.arange(len(h))
choices = choose(p, z, order)
base = h[:, 2]
task = h[idx, slot_policy(h, slots, idx // cfg["fold_size"], order)]
rows = ["method,hits,rescue,harm,slot0,slot1,slot2,slot3"]
counts = {}
for k, a in dict(
    attention=base, slot=task, **{k: h[idx, v] for k, v in choices.items()}
).items():
    counts[k] = int(a.sum())
    rows.append(
        ",".join(
            map(
                str,
                [
                    k,
                    a.sum(),
                    (a & ~base).sum(),
                    (~a & base).sum(),
                    *[a[slots == j].sum() for j in range(4)],
                ],
            )
        )
    )
winner = max(["pair", "confidence", "vote"], key=counts.get)
stats = dict(
    best=winner, passed=counts[winner] >= max(counts["attention"], counts["slot"]) + 2
)
for f, s in {
    "summary.json": json.dumps(stats, indent=2),
    "results.csv": "\n".join(rows) + "\n",
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(*rows, stats, sep="\n")
