from run import load, np, json, Path, sys

counts = load().sum(1)
totals = counts.sum(0)
passed = bool((counts[:, 2] > 0).all() and totals[2] > totals[3])
rows = [
    "task,old_rescue,new_rescue,stable_rescue,stable_loss,stable_exclusive,stable_hit"
]
for name, v in zip(["sort", "reverse", "total"], [*counts, totals]):
    rows.append(",".join(map(str, [name, *v])))
for f, s in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(dict(passed=passed)),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(*rows, passed, sep="\n")
