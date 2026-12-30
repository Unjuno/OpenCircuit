import sys
from fit import load, policies, json, np, Path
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
    gates = policies(f, lock["models"])
    data = tables(json.loads(Path("config.yaml").read_text()))
    gates["parser"] = np.array(
        [
            q[-8:-3] not in [l[:5] for l in q.splitlines()[:-1]]
            for g in data["event_test"]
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
    delta = np.column_stack(
        [(a - rates[k]).mean(1) for k in ["never", "local", "donor"]]
        + [(a - rates["never"])[:, ::-1]]
    )
    rng = np.random.default_rng(21201)
    sims = np.vstack(
        [delta[rng.integers(480, size=(250, 480))].mean(1) for _ in range(80)]
    )
    ci = np.quantile(sims, [0.005, 0.995], axis=0)
    out = dict(
        passed=bool((ci[0] > [0, 0, 0, 0, -0.05]).all()),
        contrasts=dict(
            zip(
                ["never", "local", "donor", "cross", "lookup"],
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
