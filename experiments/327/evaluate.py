from book import *
import sys, math

env = {i: json.loads(Path(f"env{i}.json").read_text()) for i in [322, 324, 325]}
expected = json.loads(Path("../27/environment.json").read_text())["frozen"]
assert all(e["frozen"] == expected and e["updated"] == 0 for e in env.values())
x = np.loadtxt("generated.csv", delimiter=",", dtype=int).reshape(26, 5, 12)
table = {tuple(r): s for r, s in json.loads(Path("decoded.json").read_text())}
pred = [[parse(table[tuple(r)]) for r in row] for row in x]
y = [parse(b + ", " + c) for _, b, c in panel()]
p = np.array([[s == v for s in row] for row, v in zip(pred, y)])
cap = np.array(
    [
        row[0][0] == v[0] and "," in table[tuple(r[0])].split("\n")[0]
        for row, r, v in zip(pred, x, y)
    ]
)
codes = Path("codes.txt").read_text().split()
scores = np.loadtxt("scores.csv", delimiter=",").reshape(26, len(codes), 2)[:, :, 0]
assert np.isfinite(scores).all()
outputs = json.loads(Path("generated.json").read_text())
cols = [[s for _, s in arm] for arm in outputs] + [[codes[i] for i in scores.argmax(1)]]
all_hits = np.column_stack(
    [p] + [cap & np.array([s.lower() == v[1] for s, v in zip(col, y)]) for col in cols]
)
h = all_hits[:, -1]
exclusive = int((h & ~p[:, :3].any(1)).sum())
rows = ["arm,exact,sequence_gains,sequence_losses,net,ci_low,ci_high,p_one_sided"]
passed = exclusive >= 2
for j, name in enumerate(
    "base instruct mean base_then_instruct instruct_then_base alphabet inventory sequence".split()
):
    a = all_hits[:, j]
    g, l = int((h & ~a).sum()), int((~h & a).sum())
    pv = sum(math.comb(g + l, k) for k in range(g, g + l + 1)) / 2 ** (g + l)
    if j in [0, 1, 2, 6]:
        passed &= pv < 0.0125
    ci = np.quantile(
        np.random.default_rng(327).choice(h.astype(int) - a, (30000, len(h))).mean(1),
        [0.025, 0.975],
    )
    rows.append(",".join(map(str, [name, a.sum(), g, l, g - l, *ci, pv])))
stats = dict(
    passed=passed,
    exclusive=exclusive,
    capital=int(cap.sum()),
    currency=int(sum(s.lower() == v[1] for s, v in zip(cols[-1], y))),
)
for f, s in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(stats, indent=2),
    "environment.json": json.dumps(env, indent=2),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
print(*rows, stats, sep="\n")
