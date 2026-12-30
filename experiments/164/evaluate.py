from fit import lock, read, np, json, Path
import sys

w = np.array(json.loads(Path("choice.json").read_text()))
np.testing.assert_allclose(w, lock(), rtol=1e-9, atol=1e-12)
assert w.shape == (8,) and (w >= 0).all() and abs(w.sum() - 1) < 1e-10
x, _ = read("train")
m = json.loads(Path("config.yaml").read_text())
labels = ["14M", "31M", "70M"] + [f"head{i}" for i in m["bank"]]
rows = ["component,weight,train_nll"] + [
    f"{name},{wt},{loss}" for name, wt, loss in zip(labels, w, x.mean((0, 1, 2)))
]
out = dict(
    train_nll=float(-np.log(np.exp(-x) @ w).mean()),
    response_mass=w[3:].sum(),
    passes=True,
)
for f, s in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(out, indent=2) + "\n",
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(s)
    assert Path(f).read_text() == s
    print(s)
