from run import audit, np, Path, json, sys

rows = audit()
a = np.array([list(map(int, row.split(","))) for row in rows[1:]])
stats = dict(
    deterministic=bool((a[:, 1] == a[:, -2]).all()),
    disjoint_sets=bool(not a[:, 2].any()),
    disjoint_transfer_vocab=bool(a[-1, 5] == 0),
)
for f, s in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(stats, indent=2),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(*rows, stats, sep="\n")
