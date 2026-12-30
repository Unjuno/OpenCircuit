import csv, io, json, sys
from pathlib import Path
import numpy as np


def main():
    c = json.loads(Path("config.yaml").read_text())
    a = np.loadtxt("../56/audit.csv", delimiter=",", skiprows=769)
    q = np.genfromtxt("choices.csv", delimiter=",", names=True, dtype=int)
    gate = np.loadtxt(
        "../56/choices.csv", delimiter=",", skiprows=1, dtype=int, usecols=0
    )
    d = {"gate": gate}
    for k in q.dtype.names:
        start = 3 if k.endswith("2") else 0
        scores = a[:, 5 + int(k.startswith("gap")) :: 2]
        assert np.array_equal(q[k], scores[:, start:].argmax(1) + start)
        d[k] = q[k]
    y = {
        k: a[np.arange(2048), ids].astype(bool).reshape(256, 4, 2).all(2)
        for k, ids in d.items()
    }
    rng = np.random.default_rng(c["seed"])
    draws = rng.integers(256, size=(c["draws"], 256), dtype=np.int16)
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "path familiar crossed gate_rescues gate_harms crossed_self_calls crossed_transfer_calls".split()
    )
    ci = {}
    for k, b in y.items():
        t = y["gate"][:, 2:]
        v = b[:, 2:]
        acts = d[k].reshape(256, 4, 2)[:, 2:]
        w.writerow(
            [
                k,
                b[:, :2].sum(),
                v.sum(),
                (t & ~v).sum(),
                (~t & v).sum(),
                (acts == 3).sum(),
                (acts == 4).sum(),
            ]
        )
        if k != "gate":
            diff = (t.astype(int) - v).mean(1)
            ci[k] = np.quantile(
                diff[draws].mean(1), [0.025 / 4, 1 - 0.025 / 4]
            ).tolist()
    out = dict(intervals=ci, passed=min(x[0] for x in ci.values()) > 0)
    if "--save" in sys.argv:
        Path("results.csv").write_text(f.getvalue())
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert Path("results.csv").read_text() == f.getvalue()
    assert json.loads(Path("summary.json").read_text()) == out
    print(out)


if __name__ == "__main__":
    main()
