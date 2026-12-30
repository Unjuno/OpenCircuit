from book import *
import math, sys

sys.path.insert(0, "../315")
from run import repeat


def read(root):
    e = json.loads((root / "environment.json").read_text())
    assert (
        e["updated"] == 0
        and e["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    x = np.loadtxt(root / "generated.csv", delimiter=",", dtype=int).reshape(
        len(panel()), 5, cfg["tokens"]
    )
    tab = {
        tuple(k): parse(v) for k, v in json.loads((root / "decoded.json").read_text())
    }
    return np.array([[tab[tuple(r)] for r in row] for row in x])


a, b = read(Path("../314")), read(Path("."))
y = np.array([f"{u}, {v}" for _, u, v in panel()])
rows = ["arm,original,rotated,gain,harm,correct_repeat,wrong_repeat,exclusive"]
for name, x, z in zip(
    "base instruct mean base_then_instruct instruct_then_base".split(), a.T, b.T
):
    u = x == y
    v = z == y
    g, h = int((v & ~u).sum()), int((u & ~v).sum())
    r = np.vectorize(repeat)(z)
    rows.append(
        ",".join(
            map(
                str,
                [
                    name,
                    u.sum(),
                    v.sum(),
                    g,
                    h,
                    (r & v).sum(),
                    (r & ~v).sum(),
                    (v & ~(b[:, :3] == y[:, None]).any(1)).sum(),
                ],
            )
        )
    )
    if name == "instruct":
        p = sum(math.comb(g + h, i) for i in range(g, g + h + 1)) / 2 ** (g + h)
        delta = v.astype(int) - u
        ci = np.quantile(
            np.random.default_rng(316).choice(delta, (30000, len(y))).mean(1),
            [0.025, 0.975],
        )
        stats = dict(p=p, passed=g - h >= 4 and p < 0.05, ci95=ci.tolist())
for f, s in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(stats, indent=2),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(*rows, stats, sep="\n")
