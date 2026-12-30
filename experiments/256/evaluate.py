from run import run, np, json, Path, sys

h = run()
counts = h.sum(0)
rows = ["method,sort,reverse,total"]
for name, a in zip(
    "base instruct mean scaled_base scaled_instruct rule learned oracle".split(), h.T
):
    rows.append(f"{name},{a[:48].sum()},{a[48:].sum()},{a.sum()}")
d = (h[:, 6].astype(int) - h[:, 5]).reshape(2, 48).mean(0)
ci = np.quantile(
    d[np.random.default_rng(256).integers(48, size=(20000, 48))].mean(1), [0.025, 0.975]
)
stats = dict(
    passed=bool(counts[6] >= max(counts[:5]) + 2 and counts[6] > counts[5]),
    learned_minus_rule_ci95=ci.tolist(),
)
for f, s in {
    "summary.json": json.dumps(stats, indent=2),
    "results.csv": "\n".join(rows) + "\n",
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(*rows, stats, sep="\n")
