from book import *
import sys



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
z = np.array([f"{v}, {u}" for _, u, v in panel()])
v = np.array([v for _, u, v in panel()])
old = a == y[:, None]
new = b == z[:, None]
pool = old[:, :3].any(1)
extra = new.any(1) & ~pool
rows = [
    "arm,before,after,gain,harm,old_participle,new_participle,new_vs_original_controls"
]
for i, name in enumerate(
    "base instruct mean base_then_instruct instruct_then_base".split()
):
    p, q = old[:, i], new[:, i]
    m = sum((s.split(", ") + [""])[1] == w for s, w in zip(a[:, i], v))
    n = sum(s.split(",")[0] == w for s, w in zip(b[:, i], v))
    rows.append(
        ",".join(
            map(
                str,
                [
                    name,
                    p.sum(),
                    q.sum(),
                    (q & ~p).sum(),
                    (~q & p).sum(),
                    m,
                    n,
                    (q & ~pool).sum(),
                ],
            )
        )
    )
    if i == 1:
        passed = bool(n - m >= 4 and q.sum() > p.sum())
        ci = np.quantile(
            np.random.default_rng(321).choice(q.astype(int) - p, (30000, 40)).mean(1),
            [0.025, 0.975],
        )
union = int((pool | extra).sum())
stats = dict(
    passed=passed,
    ci95=ci.tolist(),
    extra=int(extra.sum()),
    union=union,
    integrate=bool(extra.sum() >= 3 and union >= 35),
)
for f, s in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(stats, indent=2),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(*rows, stats, sep="\n")
