from run import predict, decide, np, json, sys, Path


def metric(y, s):
    diff = s[y, None] - s[~y][None, :]
    return dict(
        auc=float(((diff > 0) + 0.5 * (diff == 0)).mean()),
        ap=float(np.mean([y[s >= v].mean() for v in s[y]])),
        brier=float(np.mean((s - y) ** 2)),
    )


def main():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"]
    )
    cfg = json.loads(Path("config.yaml").read_text())
    x = np.loadtxt("../293/tables.csv", delimiter=",", dtype=int)
    assert len({tuple(sorted(r[:10])) for r in x}) == len(x)
    p = np.loadtxt("../293/generated.csv", delimiter=",", dtype=int).reshape(
        len(x), 10, 4
    )
    h = (p == x[:, None, 12:]).all(2)
    a, b = h[:, 8], h[:, 5]
    y = np.column_stack([b & ~a, a & ~b])
    k = np.loadtxt("kernel.csv", delimiter=",")
    np.testing.assert_allclose(k.diagonal(), 1)
    assert np.linalg.eigvalsh(k).min() > -1e-8
    idx = np.arange(len(y))
    slot = (x[:, :10] == x[:, 10, None]).argmax(1)
    fold = idx // cfg["fold_size"]
    scores = np.empty(y.shape)
    offset = np.empty(y.shape)
    for i in np.unique(fold):
        tr, te = idx[fold != i], idx[fold == i]
        scores[te] = predict(k, y, tr, te, cfg["penalty"])
        for j in range(5):
            offset[(slot == j) & (fold == i)] = y[(slot == j) & (fold != i)].mean(0)
    scores = scores.round(9)
    methods = dict(
        pair=a,
        small=b,
        medium=h[:, 6],
        large=h[:, 7],
        triple=h[:, 9],
        slot=np.where(decide(offset), b, a),
        state=np.where(decide(scores), b, a),
        oracle=a | b,
    )
    rows = ["arm,hits,rescue,harm"]
    for name, v in methods.items():
        rows.append(f"{name},{v.sum()},{(v & ~a).sum()},{(~v & a).sum()}")
    draws = np.random.default_rng(cfg["seed"]).integers(len(y), size=(20000, len(y)))
    delta = methods["state"].astype(int) - a
    ci = np.quantile(delta[draws].mean(1), [0.025, 0.975])
    stats = {
        name: metric(y[:, j], scores[:, j]) for j, name in enumerate(["rescue", "harm"])
    }
    small = int(decide(scores).sum())
    width = np.array([128, 256, 512])
    path = 2 * (15 * 72 * width**2 + 4 * 50304 * width)
    cost = (
        2 * 12 * 72 * 128**2 * len(y)
        + small * path[0]
        + (len(y) - small) * path[1:].sum()
    )
    reference = len(y) * path.sum()
    passed = (
        all(v["auc"] > 0.55 for v in stats.values())
        and methods["state"].sum() >= max(42, methods["triple"].sum() + 3)
        and cost < reference
    )
    stats["cost_ratio"] = float(cost / reference)
    stats.update(
        passed=bool(passed), ci95=ci.tolist(), switches=int(decide(scores).sum())
    )
    for f, s in {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(stats, indent=2),
        "scores.csv": "".join(f"{r},{q}\n" for r, q in scores),
    }.items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
    print(*rows, stats, sep="\n")


if __name__ == "__main__":
    main()
