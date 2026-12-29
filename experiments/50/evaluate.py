import sys, json, csv, io
from pathlib import Path
import numpy as np
from run import folds


def main():
    seen = set()
    for a, b, v, q in folds(50):
        assert len(set(b % 512)) == len(set(a)) == 256
        assert set(a) == set(b % 512)
        assert len(set(np.r_[a, v, q] % 512)) == 512
        assert not set(q) & seen
        seen.update(q)
    assert len(seen) == 1024
    h = np.loadtxt("../48/audit.csv", delimiter=",", skiprows=641, dtype=int).astype(
        bool
    )
    assert h.reshape(2, 512, 2, 6).all(2).sum(1)[:, 4].tolist() == [95, 255]
    a = np.genfromtxt("choices.csv", names=True, delimiter=",", dtype=int)
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow("name colon equals pooled transfer".split())
    y = {}
    for name in a.dtype.names:
        d = a[name]
        assert np.isin(
            d,
            [0, 1, 2]
            if name == "format"
            else [0, 1, 2, 3 if name.endswith("_native") else 4],
        ).all()
        y[name] = h[np.arange(2048), d].reshape(2, 512, 2).all(2)
        w.writerow([name, *y[name].sum(1), y[name].sum(), (d == 4).sum()])
    old, new = [y[k][1] for k in ("colon_zero", "mixed_zero")]
    out = dict(
        gains=int((new & ~old).sum()),
        losses=int((old & ~new).sum()),
        passed=bool(
            new.sum() > old.sum() and y["mixed_zero"].sum() >= y["format"].sum()
        ),
    )
    if "--save" in sys.argv:
        Path("results.csv").write_text(f.getvalue())
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert Path("results.csv").read_text() == f.getvalue()
    assert json.loads(Path("summary.json").read_text()) == out
    print(out)


if __name__ == "__main__":
    main()
