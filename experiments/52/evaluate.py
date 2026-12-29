import io, csv, json, sys
from pathlib import Path
import numpy as np


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../11/environment.json").read_text())[
            "frozen_before_and_after"
        ]
    )
    data = np.loadtxt("audit.csv", delimiter=",", skiprows=1)
    assert data.shape == (2048, 18) and np.isfinite(data[:, :14]).all()
    h = data[:, :14:2].astype(bool)
    hit = h.reshape(2, 512, 2, 7).all(2)
    nll = data[:, 1:14:2].reshape(2, 1024, 7).mean(1)
    cols = [0, 1, 2, 3, 4, 6]
    need = h[:, 5] & ~h[:, cols].any(1)
    check = data[:, 14:]
    assert np.isnan(check[~need]).all() and np.isfinite(check[need]).all()
    impossible = (check[:, ::2] > check[:, 1::2]).any(1)
    finite = ~h[:, :5].any(1).reshape(2, 512, 2).all(2)
    draws = np.random.default_rng(5201).integers(512, size=(20000, 512), dtype=np.int16)
    out = {}
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow("format path paired rescued_by_transfer lost_by_transfer nll".split())
    ci = {}
    for j, name in enumerate(["colon", "equals"]):
        y = hit[j, :, 5]
        out[name] = dict(
            required=int((finite[j] & y).sum()),
            outside=int((y & impossible.reshape(2, 512, 2)[j].any(1)).sum()),
        )
        for i, k in enumerate(
            ["14m", "31m", "mean", "self", "internal", "transfer", "weighted"]
        ):
            b = hit[j, :, i]
            w.writerow([name, k, b.sum(), (y & ~b).sum(), (~y & b).sum(), nll[j, i]])
            if j == 1 and i < 5:
                d = y.astype(int) - b
                ci[k] = np.quantile(d[draws].mean(1), [0.005, 0.995]).tolist()
    out.update(
        intervals=ci,
        passed=out["equals"]["required"] > 0 and min(v[0] for v in ci.values()) > 0,
    )
    if "--save" in sys.argv:
        Path("results.csv").write_text(f.getvalue())
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert Path("results.csv").read_text() == f.getvalue()
    assert json.loads(Path("summary.json").read_text()) == out
    print(out)


if __name__ == "__main__":
    main()
