from cycles import *
import sys, math

x = np.loadtxt("generated.csv", delimiter=",", dtype=int).reshape(2, 24, 7, 7)
np.testing.assert_array_equal(x[0, :, 0], x[1, :, 0])
a, b = (x[:, :, 1:] == x[:, :, :1]).all(-1)
rows = ["arm,short,long,rescue,harm"]
for i, name in enumerate("base selected opposite random instruct mean".split()):
    u, v = a[:, i], b[:, i]
    g, h = int((v & ~u).sum()), int((u & ~v).sum())
    rows.append(f"{name},{u.sum()},{v.sum()},{g},{h}")
p = sum(math.comb(g + h, k) for k in range(g, g + h + 1)) / 2 ** (g + h)
delta = b[:, -1].astype(float) - a[:, -1]
ci = np.quantile(
    np.random.default_rng(309).choice(delta, (30000, 24)).mean(1), [0.025, 0.975]
)
stats = dict(
    p=p,
    passed=g - h >= 4 and p < 0.05,
    ci95=ci.tolist(),
    union=[int(z.any(1).sum()) for z in (a, b)],
)
for f, s in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(stats, indent=2),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(*rows, stats, sep="\n")
