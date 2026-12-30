from run import run, Path, np, json, sys

cfg = json.loads(Path("config.yaml").read_text())
a = run()
delta = (a[:, 1].astype(int) - a[:, 0]).reshape(2, 64).mean(0)
draw = np.random.default_rng(cfg["seed"]).integers(64, size=(cfg["draws"], 64))
ci = np.quantile(delta[draw].mean(1), [0.025, 0.975])
rows = ["operation,task_only,learned,requires_scaled,missed_scaled"]
for op, b in zip(["sort", "reverse", "total"], [a[:64], a[64:], a]):
    rows.append(",".join([op, *map(str, b.sum(0))]))
for f, s in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(
        dict(ci95=ci.tolist(), passed=bool(ci[0] > 0)), indent=2
    ),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(*rows, ci, sep="\n")
