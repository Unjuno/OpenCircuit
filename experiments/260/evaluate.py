from run import *

gold, p, x = load()
rows = ["operation,arm,complete,distinct,constant,constant_all_wrong,copy_all"]
stats = {}
for i, op in enumerate(["sort", "reverse"]):
    counts = []
    for j, name in enumerate("base instruct mean scaled_base scaled_instruct".split()):
        m = metrics(gold[i], p[i, :, :, j], x)
        rows.append(",".join(map(str, [op, name, *m])))
        counts.append(m[0])
    hit = p[i] == gold[i, :, :, None]
    changed = gold[i] != x
    stats[op] = dict(
        passed=bool(min(counts[3:]) > max(counts[:3])),
        oracle_changed=int(hit.any(-1)[changed].sum()),
        oracle_complete=int(hit.any(-1).all(1).sum()),
    )
for f, s in {
    "summary.json": json.dumps(stats, indent=2),
    "results.csv": "\n".join(rows) + "\n",
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(*rows, stats, sep="\n")
