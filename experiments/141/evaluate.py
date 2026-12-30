from lock import load, Path, json, np
from router import route
import sys


def policies(x, m):
    j = route(x, m, m["threshold"])
    top = x.argmax(1)
    change = top[:, 3:] != top[:, 1, None]
    gaps = np.diff(np.sort(x, axis=1)[:, -2:], axis=1)[:, 0]
    offered = np.where(change, gaps[:, 3:], -np.inf)
    conf = np.where(offered.max(1) > gaps[:, 1], 3 + offered.argmax(1), 1)
    return j, change, conf


def compare(y, gate, draws):
    out = {}
    q = 0.025 / len(y)
    for name, h in y.items():
        d = (gate - h).reshape(16, 48).mean(1)
        lo, hi = np.quantile(d[draws].mean(1), [q, 1 - q])
        out[name] = [d.mean(), lo, hi]
    return out


def report():
    assert Path("router.py").read_bytes() == Path("../136/router.py").read_bytes()
    m = json.loads(Path("../136/choice.json").read_text())[0]
    x = load("test.csv")
    assert len(x) == 768
    j, c, k = policies(x, m)
    h = (x[:, 0] > x[:, 1:].max(1)).astype(int)
    gate = h[np.arange(len(x)), j]
    assert ((j == 1) | c.any(1)).all()
    u = np.divide(
        (h[:, 3:] * c).sum(1), c.sum(1), where=c.any(1), out=h[:, 1].astype(float)
    )
    refs = dict(small=h[:, 0], large=h[:, 1], mix=h[:, 2], layer2=h[:, 5])
    controls = dict(
        uniform=u,
        same_questions=np.where(j == 1, h[:, 1], u),
        confidence=h[np.arange(len(x)), k],
    )
    methods = {**refs, **controls, "gate": gate}
    rows = ["method,hits,novel,rescue,harm"]
    missed = ~h[:, :3].any(1)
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
    draws = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(16, size=(20000, 16))
    primary = compare(refs, gate, draws)
    secondary = compare(controls, gate, draws)
    out = dict(
        primary=primary,
        secondary=secondary,
        eligible=int(c.any(1).sum()),
        interventions=int((j != 1).sum()),
        oracle_new=int(h[missed, 3:].any(1).sum()),
        primary_pass=bool(
            gate[missed].any() and all(a[1] > 1e-12 for a in primary.values())
        ),
        selection_pass=all(a[1] > 1e-12 for a in secondary.values()),
    )
    books = ["book," + ",".join(methods)]
    for b, values in zip(
        json.loads(Path("config.yaml").read_text())["test"],
        np.column_stack(list(methods.values())).reshape(16, 48, -1).sum(1),
    ):
        books.append(",".join(map(str, [b, *values])))
    return {
        "books.csv": "\n".join(books) + "\n",
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
        if f != "books.csv":
            print(s)
