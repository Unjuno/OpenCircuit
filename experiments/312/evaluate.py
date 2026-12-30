from cycles import *
import sys


def load(f, n):
    return np.loadtxt(f, delimiter=",", dtype=int).reshape(35, n, 7)


x = load("../311/generated.csv", 7)
y = load("generated.csv", 2)
assert np.all(y[:, :, :2] == x[:, 1:2, :2]) and np.all(y[:, 1, 2] == x[:, 0, 2])
assert (
    json.loads(Path("environment.json").read_text())["frozen"]
    == json.loads(Path("../311/environment.json").read_text())["frozen"]
)
z = np.concatenate([x[:, [1, 5, 6]], y], 1)
p = (z == x[:, :1]).all(2)
rows = ["arm,exact,rescue,harm,exclusive_vs_intact_mean,wrong_first_term"]
for a, h, r in zip(
    "base instruct mean donor oracle".split(), p.T, z.transpose(1, 0, 2)
):
    rows.append(
        ",".join(
            map(
                str,
                [
                    a,
                    h.sum(),
                    (h & ~p[:, 0]).sum(),
                    (~h & p[:, 0]).sum(),
                    (h & ~p[:, :3].any(1)).sum(),
                    (r[:, :3] != x[:, 0, :3]).any(1).sum(),
                ],
            )
        )
    )
m = np.loadtxt("margin.csv")
h = p[:, 3]
assert np.all(~h | p[:, 4])
stats = dict(
    passed=bool(
        p[:, 4].sum() >= p[:, 1].sum() + 4
        and (h & ~p[:, :3].any(1)).sum() >= 2
        and (~h & p[:, 0]).sum() <= 1
    ),
    median_margin_hit_miss=[
        float(np.median(m[k])) if k.any() else None for k in (h, ~h)
    ],
)
for f, v in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(stats, indent=2),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(v)
    assert Path(f).read_text() == v
print(*rows, stats, sep="\n")
