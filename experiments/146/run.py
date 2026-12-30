from fit import fit, load, np, json, Path
from fine import fine
import runpy

api = runpy.run_path("../145/evaluate.py")
select, compare, policies = [api[k] for k in ("select", "compare", "policies")]
import time


def report():
    v = load("../136/dev.csv")
    coarse = json.loads(Path("choice.json").read_text())
    temps = json.loads(Path("fine.json").read_text())
    assert coarse == fit(v) and temps == fine(v)
    x = load("../145/test.csv")
    r, raw, j = policies(x)
    paths = list(range(3, 8))
    assert np.array_equal(j, select(x / coarse, paths))
    scaled = x / temps
    assert np.array_equal(x.argmax(1), scaled.argmax(1))
    k = select(scaled, paths)
    h = (x[:, 0] > x[:, 1:].max(1)).astype(int)
    idx = np.arange(len(h))
    y = h[idx, k]
    refs = dict(
        raw=raw, large=r["large"], mix=r["mix"], intact=h[idx, select(scaled, [0, 2])]
    )
    ci = compare(y, refs, json.loads(Path("config.yaml").read_text())["seed"])
    missed = ~h[:, :3].any(1)
    rows = ["method,hits,novel,rescue,harm"]
    for name, a in {**refs, "fine": y}.items():
        d = a - r["large"]
        rows.append(
            ",".join(
                map(str, [name, a.sum(), a[missed].sum(), (d > 0).sum(), (d < 0).sum()])
            )
        )
    out = dict(
        coarse_changes=0,
        fine_changes=int((j != k).sum()),
        mean_lo_hi=ci,
        passes=bool(y[missed].any() and all(z[1] > 1e-12 for z in ci.values())),
    )
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    start = time.perf_counter()
    for f, s in report().items():
        Path(f).write_text(s)
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.perf_counter() - start,
                numpy=np.__version__,
                model_calls=0,
                temperature_parameters=8,
            )
        )
    )
