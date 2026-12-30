from cycles import *
import sys

e = json.loads(Path("environment.json").read_text())
assert (
    e["updated"] == 0
    and e["frozen"] == json.loads(Path("../27/environment.json").read_text())["frozen"]
)
x = np.loadtxt("generated.csv", delimiter=",", dtype=int).reshape(35, 7, 7)
for i in [3, 4]:
    np.testing.assert_equal(x[:, i, :2], x[:, 1, :2])
p = (x[:, 1:] == x[:, :1]).all(2)
rows = ["arm,exact,rescue,harm,exclusive,changed_at_three"]
for j, name in enumerate("base full local random instruct mean".split()):
    a = p[:, j]
    rows.append(
        ",".join(
            map(
                str,
                [
                    name,
                    a.sum(),
                    (a & ~p[:, 0]).sum(),
                    (~a & p[:, 0]).sum(),
                    (a & (p.sum(1) == 1)).sum(),
                    (x[:, 1 + j, 2] != x[:, 1, 2]).sum(),
                ],
            )
        )
    )
a = p[:, 2]
passed = bool((a & (p.sum(1) == 1)).sum() >= 2 and (~a & p[:, 0]).sum() <= 1)
s = np.random.default_rng(311).integers(35, size=(30000, 35))
stats = dict(
    passed=passed,
    oracle=int(p.any(1).sum()),
    ci95_vs_mean=np.quantile(
        (a.astype(float) - p[:, -1])[s].mean(1), [0.025, 0.975]
    ).tolist(),
)
for f, v in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(stats, indent=2),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(v)
    assert Path(f).read_text() == v
print(*rows, stats, sep="\n")
