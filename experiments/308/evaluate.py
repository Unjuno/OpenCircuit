from run import *

cfg = json.loads(Path("config.yaml").read_text())
h = compare(*map(read, cfg["sources"]))
rows = [
    "step,smol,pythia,smol_only,pythia_only,union,any_shared_string,shared_without_joint_success"
]
for k, a in zip(["all", 1, 2, 3, 5], [h, *[h[i::4] for i in range(4)]]):
    rows.append(",".join(map(str, [k, *a.sum(0)])))
stats = dict(passed=bool(h[:, 2:4].sum(0).min() >= cfg["minimum"]))
for f, s in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(stats, indent=2),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(*rows, stats, sep="\n")
