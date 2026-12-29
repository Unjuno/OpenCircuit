from pathlib import Path
import csv, io, json, sys
import numpy as np


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../11/environment.json").read_text())[
            "frozen_before_and_after"
        ]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1, dtype=int)
    assert a.shape == (1024, 12) and np.isin(a[:, 5], range(5)).all()
    assert np.array_equal(a[:, 8], a[np.arange(1024), a[:, 5]])
    assert (np.diff(a[:, 6:9], axis=1) <= 0).all()
    hits = a[:, [0, 1, 2, 3, 4, 8]].reshape(128, 4, 2, 6).all(2)
    idx = np.random.default_rng(7301).integers(128, size=(20000, 128), dtype=np.int16)
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "path colon_comma equals_newline colon_newline equals_comma pooled rescued_by_gate lost_by_gate".split()
    )
    ci = {}
    y = hits[:, :, 5]
    for i, k in enumerate(["14m", "31m", "mean", "self", "transfer", "gate"]):
        b = hits[:, :, i]
        w.writerow([k, *b.sum(0), b.sum(), (y & ~b).sum(), (~y & b).sum()])
        if k != "gate":
            d = (y.astype(int) - b).mean(1)
            ci[k] = np.quantile(d[idx].mean(1), [0.005, 0.995]).tolist()
    tokens = a[:, 9:]
    _, counts = np.unique(tokens, axis=0, return_counts=True)
    out = dict(
        intervals=ci,
        prefix_hits=a[:, 6:9].sum(0).tolist(),
        exclusive=int((y & ~hits[:, :, :3].any(2)).sum()),
        identical_within_pair=int((tokens[::2] == tokens[1::2]).all(1).sum()),
        modal_count=int(counts.max()),
        unique=len(counts),
        triple_repeat=int((tokens == tokens[:, :1]).all(1).sum()),
        passed=min(v[0] for v in ci.values()) > 0,
    )
    if "--save" in sys.argv:
        Path("results.csv").write_text(f.getvalue())
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert Path("results.csv").read_text() == f.getvalue()
    assert json.loads(Path("summary.json").read_text()) == out
    print(out)


if __name__ == "__main__":
    main()
