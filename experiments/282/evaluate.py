from run import load, decompose, np, json, Path, sys

h = load()
cfg = json.loads(Path("config.yaml").read_text())
draws = np.random.default_rng(cfg["seed"]).integers(len(h), size=(cfg["draws"], len(h)))
rows = ["method,oracle,mixture,rescue,harm,delta_low,delta_high"]
for i, name in enumerate(["original", "scaled"]):
    a = decompose(*h[:, 3 * i : 3 * i + 3].T)
    delta = a[:, 1].astype(int) - a[:, 0]
    ci = np.quantile(delta[draws].mean(1), [0.025, 0.975])
    rows.append(",".join(map(str, [name, *a.sum(0), *ci])))
novel = int((h[:, 5] & ~h[:, :5].any(1)).sum())
stats = dict(
    passed=bool(novel >= 10 and ci[0] > 0),
    novel=novel,
    margin_only=int((h[:, 5] & ~h[:, 6]).sum()),
    attention_only=int((~h[:, 5] & h[:, 6]).sum()),
)
for f, s in {
    "summary.json": json.dumps(stats, indent=2),
    "results.csv": "\n".join(rows) + "\n",
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(*rows, stats, sep="\n")
