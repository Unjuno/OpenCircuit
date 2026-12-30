from pathlib import Path
import csv, io, json, sys, hashlib
import numpy as np
from freeze import decisions, check


def main():
    expected = json.loads(Path("../11/environment.json").read_text())[
        "frozen_before_and_after"
    ]
    expected.append(json.loads(Path("../14/environment.json").read_text())["frozen"][0])
    assert json.loads(Path("environment.json").read_text())["frozen"] == expected
    snapshot = Path("incumbent.json").read_bytes()
    assert (
        hashlib.sha256(snapshot).hexdigest()
        == json.loads(Path("freeze.json").read_text())["sha256"]
    )
    m = json.loads(snapshot)
    check(m)
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1537)
    assert a.shape == (2048, 33) and np.isfinite(a).all()
    h = a[:, :8].astype(bool)
    old, new, rescue, harm = np.loadtxt("choices.csv", delimiter=",", skiprows=1).T
    assert np.array_equal(old, np.array([0, 1, 4, 5, 6])[decisions(a[:, 16:26], m)])
    cut = json.loads(Path("fit.json").read_text())["cut"]
    assert np.array_equal(new, np.where(rescue - harm > cut, 7, old))
    actions = {
        k: np.full(2048, i)
        for i, k in enumerate(
            ["14m", "31m", "70m", "mean3", "mean2", "self", "to31", "to70"]
        )
    }
    actions.update(old=old.astype(int), new=new.astype(int))
    y = {k: h[np.arange(2048), d].reshape(256, 4, 2).all(2) for k, d in actions.items()}
    base = y["old"]
    oracle = h[:, :7].any(1).reshape(256, 4, 2).all(2)
    idx = np.random.default_rng(7101).integers(256, size=(20000, 256), dtype=np.int16)
    ci = {}
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "path colon_comma equals_newline colon_newline equals_comma pooled rescues harms required".split()
    )
    for k, b in y.items():
        w.writerow(
            [
                k,
                *b.sum(0),
                b.sum(),
                (b & ~base).sum(),
                (~b & base).sum(),
                (b & ~oracle).sum(),
            ]
        )
        if k not in ["new", "mean2"]:
            d = (y["new"].astype(int) - b).mean(1)
            ci[k] = np.quantile(d[idx].mean(1), [0.025 / 8, 1 - 0.025 / 8]).tolist()
    assert len(ci) == 8
    out = dict(
        intervals=ci,
        interventions=int((new == 7).sum()),
        seven_oracle=int(oracle.sum()),
        eight_oracle=int(h.any(1).reshape(-1, 2).all(1).sum()),
        passed=bool(min(v[0] for v in ci.values()) > 0 and (y["new"] & ~oracle).any()),
    )
    if "--save" in sys.argv:
        Path("results.csv").write_text(f.getvalue())
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert json.loads(Path("summary.json").read_text()) == out
    assert Path("results.csv").read_text() == f.getvalue()
    print(out)


if __name__ == "__main__":
    main()
