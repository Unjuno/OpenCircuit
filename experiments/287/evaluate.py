from run import *

a = load()
rows = ["slot,mix,donor_oracle,rescue,harm,beyond_five,mosaic,head_oracle,beyond_heads"]
for k, v in enumerate([a, *[a[i::5] for i in range(5)]]):
    rows.append(",".join(map(str, ["all" if k == 0 else k - 1, *v.sum(0)])))
cfg = json.loads(Path("config.yaml").read_text())
draws = np.random.default_rng(cfg["seed"]).integers(len(a), size=(cfg["draws"], len(a)))
d = a[:, 0].astype(int) - a[:, 1]
ci = np.quantile(d[draws].mean(1), [0.025, 0.975])
stats = dict(passed=bool(ci[0] > 0 and a[:, 4].sum() >= 10), ci95=ci.tolist())
for f, s in {
    "summary.json": json.dumps(stats, indent=2),
    "results.csv": "\n".join(rows) + "\n",
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(*rows, stats, sep="\n")
