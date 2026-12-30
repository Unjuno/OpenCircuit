from cycles import np, Path, json, examples, cfg
import sys


def main():
    e = json.loads(Path("environment.json").read_text())
    assert (
        e["updated"] == 0
        and e["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    x = np.loadtxt("generated.csv", delimiter=",", dtype=int).reshape(-1, 5, 3)
    old = np.loadtxt("../302/generated.csv", delimiter=",", dtype=int).reshape(-1, 9, 3)
    np.testing.assert_equal(x[:, :2], old[:, :2])
    data = np.concatenate([x, old[:, 2:4]], 1)
    path = Path("decoded.json")
    if "--save" in sys.argv:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file("/tmp/" + cfg["models"][3] + "/tokenizer.json")
        path.write_text(
            json.dumps(
                [
                    [r, tok.decode(list(r), skip_special_tokens=False)]
                    for r in sorted(set(map(tuple, data.reshape(-1, 3).tolist())))
                ],
                indent=1,
            )
        )
    table = {tuple(k): s for k, s in json.loads(path.read_text())}
    pred = np.array([[table[tuple(r)] for r in row] for row in data])
    cases = list(examples())
    assert list(pred[:, 0]) == [r[-1] for r in cases]
    h = pred[:, 1:] == pred[:, :1]
    ll = np.loadtxt("nll.csv", delimiter=",").reshape(len(x), 4, 3)
    assert np.isfinite(ll).all() and (ll >= 0).all()
    np.testing.assert_allclose(
        ll[:, 0].mean(),
        json.loads(Path("../303/summary.json").read_text())["nll"],
        atol=1e-4,
    )
    novel = h & ~h[:, [0, 4, 5]].any(1)[:, None]
    days = np.array([r[0] == "days" for r in cases])
    wrap = np.array([r[4] for r in cases])
    rows = ["arm,hits,days,months,wrap,rescue,harm,exclusive,mean_nll"]
    for i, name in enumerate("host selected opposite random instruct mean".split()):
        a = h[:, i]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        a.sum(),
                        a[days].sum(),
                        a[~days].sum(),
                        a[wrap].sum(),
                        (a & ~h[:, 0]).sum(),
                        (~a & h[:, 0]).sum(),
                        novel[:, i].sum(),
                        ll[:, i].mean() if i < 4 else "",
                    ],
                )
            )
        )
    passed = (
        h[:, 1].sum() >= np.delete(h.sum(0), 1).max() + 2 and novel[:, 1].sum() >= 2
    )
    d = (h[:, 1].astype(int) - h[:, 0]).reshape(6, 19).mean(0)
    draws = np.random.default_rng(304).integers(19, size=(30000, 19))
    stats = dict(
        passed=bool(passed),
        ci95_by_start=np.quantile(d[draws].mean(1), [0.025, 0.975]).tolist(),
    )
    for f, s in {
        "summary.json": json.dumps(stats, indent=2),
        "results.csv": "\n".join(rows) + "\n",
    }.items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
    print(*rows, stats, sep="\n")


if __name__ == "__main__":
    main()
