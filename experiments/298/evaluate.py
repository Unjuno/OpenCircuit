from run import load, np, json, Path, sys

a, b, small, pair = load()
rows = ["method,switch,hits,rescue,harm,dense_flops"]
w = np.array([128, 256, 512])
path = 2 * (15 * 72 * w * w + 4 * 50304 * w)
for name, sw, extra in [("copy", a, 128 * 50304), ("state", b, 128 * 2)]:
    v = np.where(sw, small, pair)
    cost = (
        len(v) * (2 * 12 * 72 * 128**2 + 2 * extra)
        + sw.sum() * path[0]
        + (~sw).sum() * path[1:].sum()
    )
    rows.append(
        ",".join(
            map(
                str,
                [name, sw.sum(), v.sum(), (v & ~pair).sum(), (~v & pair).sum(), cost],
            )
        )
    )
d = np.where(b, small, pair).astype(int) - np.where(a, small, pair)
cfg = json.loads(Path("config.yaml").read_text())
draws = np.random.default_rng(cfg["seed"]).integers(len(d), size=(cfg["draws"], len(d)))
ci = np.quantile(d[draws].mean(1), [0.025, 0.975])
stats = dict(
    passed=bool(ci[0] > 0),
    ci95=ci.tolist(),
    agreement=float((a == b).mean()),
    wins=int((d > 0).sum()),
    losses=int((d < 0).sum()),
)
for f, s in {
    "summary.json": json.dumps(stats, indent=2),
    "results.csv": "\n".join(rows) + "\n",
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(*rows, stats, sep="\n")
