from pathlib import Path
import sys, json, csv, io, runpy
import numpy as np


def verify_selection():
    grid, screen, val = [
        np.loadtxt(f + ".csv", delimiter=",", skiprows=1)
        for f in ["grid", "screen", "validation"]
    ]
    s = json.loads(Path("selection.json").read_text())
    assert grid.shape == (15, 4) and screen.shape == (48, 4) and val.shape == (4, 4)
    assert np.allclose(grid[grid[:, 3].argmin(), :2], s["anchor"])
    ranks = np.argsort(screen[:, 3], kind="stable")
    assert np.array_equal(screen[ranks[:3], :2], val[1:, :2])
    best = val[1:][val[1:, 3].argmin()]
    assert best[:2].tolist() == [s["head"], s["sign"]]
    assert s["use"] == bool(best[3] < val[0, 3])
    assert s["neighbor"] == s["head"] // 4 * 4 + (s["head"] + 1) % 4
    return s


def main():
    s = verify_selection()
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../11/environment.json").read_text())[
            "frozen_before_and_after"
        ]
    )
    lib = runpy.run_path("../58/evaluate.py")
    idx = lib["indices"](6101)
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1)
    assert a.shape == (1024, 14) and np.isfinite(a).all()
    h = a[:, ::2].astype(bool)
    loss = a[:, 1::2]
    assert np.array_equal(a[:, -2:], a.reshape(1024, 7, 2)[:, 4 if s["use"] else 3])
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "path title161 title4300 hits gains_vs_anchor harms_vs_anchor mean_nll ppl".split()
    )
    ci = {}
    for i, name in enumerate(
        ["14m", "31m", "mean", "anchor", "active", "neighbor", "policy"]
    ):
        y = h[:, i]
        n = loss[:, i].mean()
        w.writerow(
            [
                name,
                y[:512].sum(),
                y[512:].sum(),
                y.sum(),
                (y & ~h[:, 3]).sum(),
                (~y & h[:, 3]).sum(),
                n,
                np.exp(n),
            ]
        )
        if i not in [4, 6]:
            ci[name] = dict(
                em=lib["interval"](h[:, 6].astype(int) - y, idx),
                nll=lib["interval"](loss[:, i] - loss[:, 6], idx),
            )
    out = dict(
        intervals=ci,
        passed=all(z[0] > 0 for pair in ci.values() for z in pair.values()),
    )
    if "--save" in sys.argv:
        Path("summary.json").write_text(json.dumps(out, indent=2))
        Path("results.csv").write_text(f.getvalue())
    assert Path("results.csv").read_text() == f.getvalue()
    assert json.loads(Path("summary.json").read_text()) == out
    print(out)


if __name__ == "__main__":
    main()
