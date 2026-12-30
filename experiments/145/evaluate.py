from lock import load, Path, json, np
from router import route
import sys


def select(x, paths):
    top = x.argmax(1)
    gaps = np.diff(np.sort(x, axis=1)[:, -2:], axis=1)[:, 0]
    eligible = top[:, paths] != top[:, 1, None]
    choices = np.where(eligible, gaps[:, paths], -np.inf)
    return np.where(choices.max(1) > gaps[:, 1], np.array(paths)[choices.argmax(1)], 1)


def compare(chosen, refs, seed):
    draws = np.random.default_rng(seed).integers(16, size=(20000, 16))
    ci = {}
    q = 0.025 / len(refs)
    for name, y in refs.items():
        d = (chosen - y).reshape(16, 48).mean(1)
        ci[name] = [d.mean(), *np.quantile(d[draws].mean(1), [q, 1 - q])]
    return ci


def policies(x):
    m = json.loads(Path("../136/choice.json").read_text())[0]
    w = json.loads(Path("../142/choice.json").read_text())[1]["w"]
    h = (x[:, 0] > x[:, 1:].max(1)).astype(int)
    idx = np.arange(len(x))
    a = x @ w
    refs = dict(
        small=h[:, 0],
        large=h[:, 1],
        mix=h[:, 2],
        gate=h[idx, route(x, m, m["threshold"])],
        expanded=(a[:, 0] > a[:, 1:].max(1)).astype(int),
        intact_gap=h[idx, select(x, [0, 2])],
    )
    j = select(x, list(range(3, 8)))
    return refs, h[idx, j], j


def report():
    x = load("test.csv")
    assert (
        len(x) == 768
        and Path("router.py").read_bytes() == Path("../136/router.py").read_bytes()
    )
    refs, y, j = policies(x)
    cfg = json.loads(Path("config.yaml").read_text())
    ci = compare(y, refs, cfg["seed"])
    methods = {**refs, "confidence": y}
    missed = ~np.column_stack(list(refs.values())[:3]).any(1)
    rows = ["method,hits,novel,rescue,harm"]
    for name, v in methods.items():
        d = v - refs["large"]
        rows.append(
            ",".join(
                map(str, [name, v.sum(), v[missed].sum(), (d > 0).sum(), (d < 0).sum()])
            )
        )
    books = ["id," + ",".join(methods)]
    for b, vals in zip(
        cfg["test"], np.column_stack(list(methods.values())).reshape(16, 48, -1).sum(1)
    ):
        books.append(",".join(map(str, [b, *vals])))
    out = dict(
        mean_lo_hi=ci,
        interventions=int((j != 1).sum()),
        passes=bool(y[missed].any() and all(v[1] > 1e-12 for v in ci.values())),
    )
    return {
        "results.csv": "\n".join(rows) + "\n",
        "books.csv": "\n".join(books) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


def write(files):
    for f, s in files.items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
        if f != "books.csv":
            print(s)


if __name__ == "__main__":
    write(report())
