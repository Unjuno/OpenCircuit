from run import np, json, Path, sys, generate, triples
import re


def report():
    strings = np.array(generate())
    rows = [
        "task,group,method,n,hits,copy,reverse,malformed,wrong_inventory_well_formed"
    ]
    data = triples()
    asc = np.array([r == sorted(r) for r in data])
    desc = np.array([r == sorted(r, reverse=True) for r in data])
    mask = ~(asc | desc)
    d = np.zeros(71)
    for i, task in enumerate(["sort", "reverse"]):
        gold = np.array([str(sorted(r) if not i else r[::-1]) for r in data])
        for j, method in enumerate(["base", "instruct", "average", "combined"]):
            a = strings[i * 71 : i * 71 + 71, j]
            hits = a == gold
            if j >= 2:
                d += hits * (1 if j == 3 else -1) * (mask if i == 0 else 1)
            copy = a == np.array(list(map(str, data)))
            reverse = a == np.array([str(r[::-1]) for r in data])
            bad = np.array(
                [not bool(re.fullmatch(r"\[[0-9], [0-9], [0-9]\]", s)) for s in a]
            )
            wrong = np.array(
                [not m and sorted(s) != sorted(str(r)) for s, r, m in zip(a, data, bad)]
            )
            for k, g in [("ascending", asc), ("descending", desc), ("mixed", mask)]:
                rows.append(
                    ",".join(
                        map(
                            str,
                            [
                                task,
                                k,
                                method,
                                g.sum(),
                                *[
                                    (v & g).sum()
                                    for v in [hits, copy, reverse, bad, wrong]
                                ],
                            ],
                        )
                    )
                )
    w = 1 + mask.astype(int)
    idx = np.random.default_rng(24901).integers(71, size=(20000, 71))
    ci = np.quantile(d[idx].sum(1) / w[idx].sum(1), [0.025, 0.975])
    out = dict(
        n=int(w.sum()),
        net=int(d.sum()),
        gain=d.sum() / w.sum(),
        ci=ci.tolist(),
        passed=bool(ci[0] > 0),
    )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
