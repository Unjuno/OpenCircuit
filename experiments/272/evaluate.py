from tables268 import *
import sys

env = json.loads(Path("environment.json").read_text())
assert (
    env["updated"] == 0
    and env["frozen"]
    == json.loads(Path("../27/environment.json").read_text())["frozen"]
)
x = np.loadtxt("tables.csv", delimiter=",", dtype=int)
m = match(x[:, :26])
a = np.loadtxt("descriptor.csv", delimiter=",").reshape(128, 2, 270)
assert np.isfinite(a).all() and abs(a).max() <= 1


def top(v):
    return np.argsort(-v.mean(0), kind="stable")[:2].tolist()


stats = {}
rows = ["model,layer,head,mean,early,late,slot0,slot1,slot2,slot3"]
for n, z in zip(["base", "instruct"], a.transpose(1, 0, 2)):
    ids = top(z)
    first, last = top(z[:64]), top(z[64:])
    stats[n] = dict(
        heads=ids,
        early=first,
        late=last,
        passed=bool(z[:, ids[0]].mean() > 0.05 and ids[0] in first and ids[0] in last),
    )
    for j, v in enumerate(z.T):
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        n,
                        *divmod(j, 9),
                        *[
                            round(float(w.mean()), 8)
                            for w in [v, v[:64], v[64:], *[v[r] for r in m.T]]
                        ],
                    ],
                )
            )
        )
for f, s in {
    "summary.json": json.dumps(stats, indent=2),
    "results.csv": "\n".join(rows) + "\n",
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(stats)
