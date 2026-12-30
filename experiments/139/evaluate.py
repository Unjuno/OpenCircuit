from lock import load, Path, json, np
from router import route
import sys


def decisions(x, m):
    top = x.argmax(1)
    changed = top[:, 3:] != top[:, 1, None]
    j = route(x, m, m["threshold"])
    return changed, j


def controls(h, changed, j, rate):
    base = h[:, 1]
    n = changed.sum(1)
    uniform = np.divide(
        (changed * h[:, 3:]).sum(1), n, out=base.astype(float), where=n > 0
    )
    return uniform, base + rate * (uniform - base), np.where(j == 1, base, uniform)


def report(m, original=None):
    x = load("../139/test.csv")
    v = load("../136/dev.csv")
    a, b = decisions(v, m)
    rate = (b != 1).sum() / a.any(1).sum()
    changed, j = decisions(x, m)
    h = (x[:, 0] > x[:, 1:].max(1)).astype(int)
    gate = h[np.arange(192), j]
    uniform, thin, same = controls(h, changed, j, rate)
    methods = dict(
        small=h[:, 0],
        large=h[:, 1],
        mix=h[:, 2],
        layer2=h[:, 5],
        uniform=uniform,
        thin=thin,
        same_questions=same,
    )
    if original is not None:
        methods["original"] = h[np.arange(192), decisions(x, original)[1]]
    draws = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(16, size=(20000, 16))
    ci = {}
    q = 0.025 / len(methods)
    for name, y in methods.items():
        d = (gate - y).reshape(16, 12).mean(1)
        ci[name] = [d.mean(), *np.quantile(d[draws].mean(1), [q, 1 - q])]
    methods["gate"] = gate
    missed = ~h[:, :3].any(1)
    rows = ["method,expected_hits,novel,rescue,harm"]
    for name, y in methods.items():
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        y.sum(),
                        y[missed].sum(),
                        y[h[:, 1] == 0].sum(),
                        (1 - y[h[:, 1] == 1]).sum(),
                    ],
                )
            )
        )
    out = dict(
        mean_lo_hi=ci,
        eligible=int(changed.any(1).sum()),
        interventions=int((j != 1).sum()),
        validation_rate=rate,
        passes=bool(gate[missed].any() and all(c[1] > 1e-12 for c in ci.values())),
    )
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


def write(result):
    for f, s in result.items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
        print(s)


if __name__ == "__main__":
    assert Path("router.py").read_bytes() == Path("../136/router.py").read_bytes()
    write(report(json.loads(Path("../136/choice.json").read_text())[0]))
