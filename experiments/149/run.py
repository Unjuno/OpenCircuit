import sys, runpy, time, itertools

sys.path.insert(0, "../148")
from lock import load, np, json, Path

choose = runpy.run_path("../148/evaluate.py")["choose"]


def banks():
    return [
        list(s) for s in itertools.combinations(range(4, 14), 5) if s[0] < 9 <= s[-1]
    ]


def report():
    x = load("../148/test.csv")
    h = (x[:, 0] > x[:, 1:].max(1)).astype(int)
    missed = ~h[:, :4].any(1)

    def hits(ids):
        return h[np.arange(len(x)), choose(x, ids)]

    mixed = np.stack([hits(ids) for ids in banks()])
    y = mixed.mean(0)
    refs = {"from14": hits(list(range(4, 9))), "from31": hits(list(range(9, 14)))}
    draws = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(16, size=(20000, 16))
    ci = {}
    rows = ["method,hits,novel,rescue,harm"]
    for name, a in {**refs, "mixed": y}.items():
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        a.sum(),
                        a[missed].sum(),
                        a[h[:, 2] == 0].sum(),
                        (1 - a[h[:, 2] == 1]).sum(),
                    ],
                )
            )
        )
        if name != "mixed":
            d = (y - a).reshape(16, 12).mean(1)
            ci[name] = [d.mean(), *np.quantile(d[draws].mean(1), [0.0125, 0.9875])]
    out = dict(
        mean_lo_hi=ci,
        minimum=int(mixed.sum(1).min()),
        maximum=int(mixed.sum(1).max()),
        passes=bool(y[missed].sum() >= 1 and all(a[1] > 1e-12 for a in ci.values())),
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
                updates=0,
            )
        )
    )
