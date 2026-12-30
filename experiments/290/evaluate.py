import sys, json, numpy as np
from pathlib import Path

env = json.loads(Path("environment.json").read_text())
assert (
    env["updated"] == 0
    and env["frozen"]
    == json.loads(Path("../70/environment.json").read_text())["frozen"]
)
g = json.loads(Path("config.yaml").read_text())["scales"]
p = np.loadtxt("generated.csv", delimiter=",", dtype=int).reshape(128, len(g), 2, 3)
old = np.loadtxt("../289/generated.csv", delimiter=",", dtype=int).reshape(128, 6, 3)
np.testing.assert_equal(p[:, 0], old[:, [0, 3]])
np.testing.assert_equal(p[:, -1], old[:, [1, 4]])
y = np.loadtxt("../268/tables.csv", delimiter=",", dtype=int)[:, 26:]
base = (old[:, 2] == y).all(1)
h = (p == y[:, None, None]).all(3)
repeat = (p == p[:, :, :, :1]).all(3)
rows = ["scale,single,triple,rescue,harm,new,single_repeat,triple_repeat,low,high"]
ok = []
draws = np.random.default_rng(290).integers(128, size=(20000, 128))
for i, k in enumerate(g):
    a, b = h[:, i].T
    new = (b & ~a & ~base).sum()
    ci = np.quantile((b.astype(int) - base)[draws].mean(1), [0.025, 0.975])
    rows.append(
        ",".join(
            map(
                str,
                [
                    k,
                    a.sum(),
                    b.sum(),
                    (b & ~base).sum(),
                    (~b & base).sum(),
                    new,
                    *repeat[:, i].sum(0),
                    *ci,
                ],
            )
        )
    )
    if (
        a.sum() >= h[:, 0, 0].sum() + 5
        and b.sum() >= max(base.sum() + 3, h[:, 0, 1].sum() + 2)
        and new >= 2
    ):
        ok.append((k, int(b.sum())))
stats = dict(passed=bool(ok), choice=max(ok, key=lambda x: x[1])[0] if ok else None)
for f, s in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(stats, indent=2),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(*rows, stats, sep="\n")
