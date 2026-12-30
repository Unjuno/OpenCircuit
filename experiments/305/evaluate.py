from cycles import np, Path, json, examples, cfg
import sys


def main():
    e = json.loads(Path("environment.json").read_text())
    assert (
        e["updated"] == 0
        and e["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    data = np.loadtxt("generated.csv", delimiter=",", dtype=int).reshape(76, 7, 3)
    x = data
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
    from collections import Counter

    def exact(d):
        c = Counter({0: 1})
        for v in d:
            nxt = Counter()
            for k, n in c.items():
                nxt[k + v] += n
                nxt[k - v] += n
            c = nxt
        return sum(n for k, n in c.items() if k >= sum(d)) / 2 ** len(d)

    probs = {}
    for j, name in enumerate("host selected opposite random instruct mean".split()):
        if j != 1:
            probs[name] = exact(
                (h[:, 1].astype(int) - h[:, j]).reshape(4, 19).sum(0).tolist()
            )
    stats = dict(
        passed=bool(max(probs.values()) <= 0.01 and novel[:, 1].sum() >= 2),
        p=probs,
        old_new=h.reshape(2, 38, 6).sum(1).tolist(),
        nll_gain=float((ll[:, 0] - ll[:, 1]).mean()),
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
