from cycles import *
import sys


def read(path):
    return np.loadtxt(path + "generated.csv", delimiter=",", dtype=int).reshape(
        35, -1, 7
    )


x = read("../311/")
y = read("./")
np.testing.assert_equal(y[:, 0], read("../312/")[:, 0])
np.testing.assert_equal(y[:, 1:, :6], np.stack([x[:, 1, :6], y[:, 0, :6]], 1))
assert (
    json.loads(Path("environment.json").read_text())["frozen"]
    == json.loads(Path("../311/environment.json").read_text())["frozen"]
)
ok = np.concatenate([x[:, [1, 5, 6]], y], 1) == x[:, :1]
p = ok.all(2)
rows = [
    "arm,exact,rescue,harm,exclusive_vs_intact_mean,first_ok,first_error_at_tens2,first_error_at_units2"
]
for a, h, r in zip(
    "base instruct mean first last both".split(), p.T, ok.transpose(1, 0, 2)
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
                    r[:, :3].all(1).sum(),
                    (r[:, :5].all(1) & ~r[:, 5]).sum(),
                    (r[:, :6].all(1) & ~r[:, 6]).sum(),
                ],
            )
        )
    )
h = p[:, -1]
g = p.astype(int)
interaction = g[:, 5] - g[:, 4] - g[:, 3] + g[:, 0]
s = np.random.default_rng(313).integers(35, size=(30000, 35))
stats = dict(
    passed=bool(h.sum() > p[:, :3].sum(0).max() and (h & ~p[:, :3].any(1)).sum() >= 2),
    interaction=int(interaction.sum()),
    ci95_interaction_rate=np.quantile(interaction[s].mean(1), [0.025, 0.975]).tolist(),
    joint_only=int((h & ~p[:, :5].any(1)).sum()),
)
for f, v in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(stats, indent=2),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(v)
    assert Path(f).read_text() == v
print(*rows, stats, sep="\n")
