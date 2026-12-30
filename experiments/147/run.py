import sys, time, runpy

sys.path.insert(0, "../145")
from lock import load, np, json, Path

api = runpy.run_path("../145/evaluate.py")


def alternatives(x):
    z = x[:, :, [1, 3, 4, 5, 6, 7]]
    top = z.argmax(1)
    votes = (top[:, :, None] == top[:, None, :]).sum(2)
    gap = np.diff(np.sort(z, axis=1)[:, -2:], axis=1)[:, 0]
    i = np.arange(len(z))
    return top[i, gap.argmax(1)], top[i, votes.argmax(1)]


def report():
    x = load("../145/test.csv")
    refs, y, j = api["policies"](x)
    a, b = alternatives(x)
    controls = dict(maximum=(a == 0).astype(int), majority=(b == 0).astype(int))
    ci = api["compare"](
        y, controls, json.loads(Path("config.yaml").read_text())["seed"]
    )
    rows = ["method,hits,rescued_vs_filtered,harmed_vs_filtered"]
    for name, v in controls.items():
        d = v - y
        rows.append(",".join(map(str, [name, v.sum(), (d > 0).sum(), (d < 0).sum()])))
    out = dict(mean_lo_hi=ci, passes=all(z[1] > 1e-12 for z in ci.values()))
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
                updates=0,
            )
        )
    )
