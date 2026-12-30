from lock import load, Path, json, np
import sys


def choose(x, ids):
    top = x.argmax(1)
    gap = np.diff(np.sort(x, axis=1)[:, -2:], axis=1)[:, 0]
    g = np.where(top[:, ids] != top[:, 2, None], gap[:, ids], -np.inf)
    return np.where(g.max(1) > gap[:, 2], np.asarray(ids)[g.argmax(1)], 2)


def report():
    x = load("test.csv")
    assert x.shape == (192, 5, 14)
    h = (x[:, 0] > x[:, 1:].max(1)).astype(int)
    refs = {n: h[:, k] for k, n in enumerate(["14M", "31M", "70M", "mix"])}
    for name, ids in [
        ("from14", list(range(4, 9))),
        ("from31", list(range(9, 14))),
        ("pooled", list(range(4, 14))),
    ]:
        j = choose(x, ids)
        refs[name] = h[np.arange(len(x)), j]
    y = refs["pooled"]
    draws = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(16, size=(20000, 16))
    ci = {}
    rows = ["method,hits,novel,rescue,harm"]
    missed = ~h[:, :4].any(1)
    for name, r in refs.items():
        d = r - h[:, 2]
        rows.append(
            ",".join(
                map(str, [name, r.sum(), r[missed].sum(), (d > 0).sum(), (d < 0).sum()])
            )
        )
        if name != "pooled":
            delta = (y - r).reshape(16, 12).mean(1)
            ci[name] = [
                delta.mean(),
                *np.quantile(delta[draws].mean(1), [0.025 / 6, 1 - 0.025 / 6]),
            ]
    out = dict(
        mean_lo_hi=ci,
        oracle_new=int(h[missed, 4:].any(1).sum()),
        interventions=int((j != 2).sum()),
        passes=bool(y[missed].any() and all(z[1] > 1e-12 for z in ci.values())),
    )
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
        print(s)
