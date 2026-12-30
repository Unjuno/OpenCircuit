from pathlib import Path
import numpy as np
import sys, json


def report():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["length"] == 58
        and env["frozen"]
        == json.loads(Path("../225/environment.json").read_text())["frozen"]
    )
    x = np.loadtxt("timing.csv", delimiter=",", dtype=int)
    assert x.shape == (384, 14)
    np.testing.assert_array_equal(x[:, 10], x[:, 12])
    prefix = (x[:, :4] == x[:, 6:10]).all(1)
    a = prefix & (x[:, 4:6] == x[:, 10:12]).all(1)
    b = prefix & (x[:, 4:6] == x[:, 12:14]).all(1)
    rows = ["task,n,intact,last,rescue,harm"]
    for k, task in [
        ("lookup", np.arange(384) % 4 == 0),
        ("cross", np.arange(384) % 4 != 0),
    ]:
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        k,
                        task.sum(),
                        (task & a).sum(),
                        (task & b).sum(),
                        (task & b & ~a).sum(),
                        (task & a & ~b).sum(),
                    ],
                )
            )
        )

    def rates(y):
        z = y.reshape(-1, 4)
        return z[:, 0].astype(int) * 3 + z[:, 1:].sum(1)

    d = rates(b) - rates(a)
    ci = np.quantile(
        d[np.random.default_rng(22701).integers(96, size=(20000, 96))].mean(1) / 6,
        [0.025, 0.975],
    )
    out = dict(
        intact=rates(a).mean() / 6,
        last=rates(b).mean() / 6,
        delta=d.mean() / 6,
        ci=ci.tolist(),
        decision="transport"
        if ci[0] > 0
        else "reversal"
        if ci[1] < 0
        else "inconclusive",
    )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
