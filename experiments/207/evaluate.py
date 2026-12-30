import numpy as np, json, sys
from pathlib import Path
from dates import tables


def task(h):
    return np.column_stack([h[:, 0], h[:, 1:].mean(1)])


def report():
    env = json.loads(Path("slice_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    )
    z = np.loadtxt("slice.csv", delimiter=",", skiprows=1).reshape(320, 4, 12)
    assert np.isfinite(z).all() and z[:, :, 9:11].max() <= 1e-5
    gates = json.loads(Path("../206/summary.json").read_text())
    take = z[:, :, 8] >= gates[1]["threshold"]
    np.testing.assert_array_equal(np.where(take, z[:, :, 6], z[:, :, 5]), z[:, :, 11])
    h = (z[:, :, :2] == z[:, :, 3:5]).all(2)[:, :, None] & (
        z[:, :, 2, None] == z[:, :, 5:7]
    )
    cfg = json.loads(Path("config.yaml").read_text())
    rule = np.array(
        [
            [q[-8:-3] not in [line[:5] for line in q.splitlines()[:-1]] for q, _ in g]
            for g in tables(cfg)["slice"]
        ]
    )
    assert not rule[:, 0].any() and rule[:, 1:].all()
    methods = dict(
        intact=np.zeros_like(rule),
        always=np.ones_like(rule),
        small=z[:, :, 7] >= gates[0]["threshold"],
        big=take,
        parser=rule,
    )
    paths = {k: np.where(t, h[:, :, 1], h[:, :, 0]) for k, t in methods.items()}
    rows = ["path,lookup,cross,balanced,rescue,harm,taken"]
    for k, y in paths.items():
        d = y.astype(int) - paths["intact"]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        k,
                        y[:, 0].sum(),
                        y[:, 1:].sum(),
                        task(y).mean(),
                        (d > 0).sum(),
                        (d < 0).sum(),
                        methods[k].sum(),
                    ],
                )
            )
        )
    out = dict(
        max_errors=z[:, :, 9:11].max((0, 1)).tolist(),
        novel_vs_parser=int((paths["big"] & ~paths["parser"]).sum()),
    )
    draws = np.random.default_rng(20701).integers(320, size=(20000, 320))
    passed = True
    for k in ["intact", "always", "small", "lookup"]:
        diff = task(paths["big"]) - task(paths["intact" if k == "lookup" else k])
        d = diff[:, 0] if k == "lookup" else diff.mean(1)
        ci = np.quantile(d[draws].mean(1), [0.025 / 4, 1 - 0.025 / 4])
        out[k] = [d.mean(), *ci]
        if ci[0] <= (-0.05 if k == "lookup" else 0):
            passed = False
    out["passes"] = passed
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
