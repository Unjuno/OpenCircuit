from pathlib import Path
import numpy as np
import json, sys, csv, io


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../11/environment.json").read_text())[
            "frozen_before_and_after"
        ]
    )
    h = np.loadtxt("audit.csv", delimiter=",", skiprows=641, dtype=int).astype(bool)
    q = np.genfromtxt("choices.csv", delimiter=",", names=True, dtype=int)
    d = {
        name: np.full(2048, i)
        for i, name in enumerate(["14m", "31m", "mean", "weighted", "transfer"])
    }
    d.update({k: q[k] for k in q.dtype.names})
    fit = json.loads(Path("fit.json").read_text())
    scores = np.array(fit["validation"])
    menus = np.column_stack(list(d.values())[:7])
    for k, ids in [
        ("fixed", scores[:, :5].argmax(1)),
        ("selected", scores.argmax(1)),
        ("hybrid", [5, 4]),
    ]:
        assert np.array_equal(d[k], menus[np.arange(2048), np.repeat(ids, 1024)])
    y = {k: h[np.arange(2048), a].reshape(2, 512, 2).all(2) for k, a in d.items()}
    draws = np.random.default_rng(5501).integers(512, size=(20000, 512), dtype=np.int16)
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow("path colon equals pooled rescues_vs_fixed losses_vs_fixed".split())
    ci = {}
    for k, b in y.items():
        w.writerow(
            [k, *b.sum(1), b.sum(), (b & ~y["fixed"]).sum(), (~b & y["fixed"]).sum()]
        )
        if k in ["14m", "31m", "mean", "transfer", "fixed", "mixed"]:
            diff = (y["selected"].astype(int) - b).mean(0)
            ci[k] = np.quantile(
                diff[draws].mean(1), [0.025 / 6, 1 - 0.025 / 6]
            ).tolist()
    out = dict(intervals=ci, passed=min(v[0] for v in ci.values()) > 0)
    if "--save" in sys.argv:
        Path("summary.json").write_text(json.dumps(out, indent=2))
        Path("results.csv").write_text(f.getvalue())
    assert Path("results.csv").read_text() == f.getvalue()
    assert json.loads(Path("summary.json").read_text()) == out
    print(out)


if __name__ == "__main__":
    main()
