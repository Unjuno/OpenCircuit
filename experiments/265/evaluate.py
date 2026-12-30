from run import assemble, recover, Path, json, sys, np

a = assemble()
inputs, repeated = recover(a)
hit = a[:, :, 1:] == a[:, :, :1]
changed = inputs[None, :] != a[:, :, 0]
rows = ["task,arm,identity,changed,complete,wrong_copy"]
stats = {}
for i, op in enumerate(["sort", "reverse"]):
    keep = changed[i]
    assert keep.sum() == 180
    for j, name in enumerate("base instruct mean host import random".split()):
        h = hit[i, :, j]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        op,
                        name,
                        h[~keep].sum(),
                        h[keep].sum(),
                        h.reshape(-1, 3).all(1).sum(),
                        ((a[i, :, j + 1] == inputs) & keep).sum(),
                    ],
                )
            )
        )
    delta = hit[i, :, 4].astype(int) - hit[i, :, 3]
    gain = [int(delta[keep & (repeated == r)].sum()) for r in range(10)]
    complete = hit[i, :, 4].reshape(-1, 3).all(1).sum()
    stats[op] = dict(
        by_repeated_digit=gain,
        passed=bool(sum(g > 0 for g in gain) >= 8 and complete > 0),
    )
for f, s in {
    "summary.json": json.dumps(stats, indent=2),
    "results.csv": "\n".join(rows) + "\n",
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(*rows, stats, sep="\n")
