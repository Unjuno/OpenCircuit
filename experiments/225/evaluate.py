from pathlib import Path
import numpy as np
import sys, json


def report():
    env = json.loads(Path("environment.json").read_text())
    donor = json.loads(Path("donor.json").read_text())
    assert env["updated"] == donor["updated"] == 0
    assert donor["sha"] == json.loads(Path("../220/gates.json").read_text())["sha"]
    assert (
        env["frozen"]
        == json.loads(Path("../224/environment.json").read_text())["frozen"]
    )
    x = np.loadtxt("timing.csv", delimiter=",", dtype=int)
    gates = np.loadtxt("donor.csv", delimiter=",")
    assert x.shape == (768, 18) and gates.shape == (768, 2)
    np.testing.assert_array_equal(gates[:, 0], np.arange(len(x)) % 4 != 0)
    np.testing.assert_array_equal(x[:, [10, 12]], x[:, [14, 16]])
    p = (x[:, :4] == x[:, 6:10]).all(1)
    y = (x[:, None, 4:6] == x[:, 10:].reshape(768, 4, 2)).all(2) & p[:, None]
    a, b, c, d = y.T
    hits = dict(
        intact=a,
        first=b,
        last=c,
        both=d,
        structural=np.where(gates[:, 1] >= 0, c, a),
        parser=np.where(gates[:, 0], c, a),
    )
    rows = ["method,lookup,cross,balanced,rescue,harm,net"]
    rates = {}
    for k, h in hits.items():
        v = h.reshape(-1, 4)
        rates[k] = 3 * v[:, 0].astype(int) + v[:, 1:].sum(1)
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        k,
                        v[:, 0].sum(),
                        v[:, 1:].sum(),
                        rates[k].mean() / 6,
                        (h & ~a).sum(),
                        (~h & a).sum(),
                        h.sum() - a.sum(),
                    ],
                )
            )
        )
    contrasts = ["intact", "both", "lookup", "structural", "parser"]
    diff = np.column_stack(
        [
            rates["last"] - rates[k]
            if k != "lookup"
            else (c[::4].astype(int) - a[::4]) * 6
            for k in contrasts
        ]
    )
    rng = np.random.default_rng(22501)
    sims = np.vstack(
        [diff[rng.integers(192, size=(250, 192))].mean(1) / 6 for _ in range(80)]
    )
    ci = np.quantile(sims, [0.025 / 3, 1 - 0.025 / 3], axis=0)
    out = dict(
        passed=bool((ci[0, :3] > [0, 0, -0.05]).all()),
        contrasts=dict(
            zip(contrasts, np.column_stack([diff.mean(0) / 6, ci.T]).tolist())
        ),
        exclusive_last=int((c & ~a & ~b & ~d).sum()),
        lost_vs_both=int((~c & d).sum()),
        prefix=int(p.sum()),
    )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
