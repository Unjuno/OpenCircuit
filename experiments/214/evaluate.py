import sys

sys.path.insert(0, "../212")
from refit import load, score, fit, json, np, Path
from dates import tables


def tasks(y):
    z = y.reshape(-1, 4)
    return np.column_stack([z[:, 0], z[:, 1:].mean(1)])


def report():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    )
    lock = json.loads(Path("../211/lock.json").read_text())
    assert lock["selected"] == "A" and lock["advance"]
    f, h = load("test")
    assert h.shape == (1920, 2)
    models = json.loads(Path("lock.json").read_text())
    for k, m in fit().items():
        np.testing.assert_allclose(score(f, models, k), score(f, {k: m}, k), atol=1e-8)
        assert m["threshold"] == models[k]["threshold"]
    models["A"] = lock["models"]["A"]
    gates = {k: score(f, models, k) >= m["threshold"] for k, m in models.items()}
    gates["never"] = np.zeros(len(f), bool)
    data = tables(json.loads(Path("config.yaml").read_text()))
    gates["parser"] = np.array(
        [
            q[-8:-3] not in [l[:5] for l in q.splitlines()[:-1]]
            for g in data["ablation"]
            for q, _ in g
        ]
    )
    np.testing.assert_array_equal(gates["parser"], np.arange(len(f)) % 4 != 0)
    gates["always"] = np.ones(len(f), bool)
    rows = ["policy,lookup,cross,balanced,taken,rescue,harm,targeting"]
    rates = {}
    for k, t in gates.items():
        y = np.where(t, h[:, 1], h[:, 0])
        rates[k] = tasks(y)
        d = y.astype(int) - h[:, 0]
        targeting = (
            tasks(d).mean()
            - tasks(t).mean(0) @ tasks(h[:, 1].astype(int) - h[:, 0]).mean(0) / 2
        )
        rows.append(
            f"{k},{y[::4].sum()},{y.sum() - y[::4].sum()},{rates[k].mean()},{t.sum()},{sum(d > 0)},{sum(d < 0)},{targeting}"
        )
    a = rates["A"]
    delta = np.column_stack([(a - rates[k]).mean(1) for k in ["L", "D", "parser"]])
    rng = np.random.default_rng(21401)
    sims = np.vstack(
        [delta[rng.integers(480, size=(250, 480))].mean(1) for _ in range(80)]
    )
    ci = np.quantile(sims, [0.025 / 3, 1 - 0.025 / 3], axis=0)
    out = dict(
        passed=bool((ci[0] > 0).all()),
        contrasts=dict(
            zip(
                ["L", "D", "parser"],
                np.column_stack([delta.mean(0), ci.T]).tolist(),
            )
        ),
    )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
