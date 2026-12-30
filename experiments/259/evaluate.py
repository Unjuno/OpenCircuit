from lists import np, json, Path, triples, examples
import sys


def decoded(name, arrays, save):
    path = Path(name + ".json")
    sequences = sorted({tuple(row) for a in arrays for row in a.tolist()})
    if save:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file("/tmp/" + name + "/tokenizer.json")
        path.write_text(
            json.dumps(
                [
                    [r, tok.decode(list(r), skip_special_tokens=False)]
                    for r in sequences
                ],
                indent=1,
            )
        )
    d = {tuple(r): s for r, s in json.loads(path.read_text())}
    assert sorted(d) == sequences
    return [np.array([d[tuple(r)] for r in a]) for a in arrays]


def load(save):
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    ops = ["sort", "reverse"]
    x = np.vstack(
        [np.loadtxt(k + ".csv", delimiter=",", dtype=int) for k in ops]
    ).reshape(180, 6, 9)
    gold, *p = decoded("SmolLM2-135M-Instruct", x.transpose(1, 0, 2), save)
    assert list(gold) == [y for k in ops for _, y in examples(k)]
    return gold, np.array(p).T, np.array(list(map(str, triples() * 2)))


def main():
    save = "--save" in sys.argv
    gold, p, inputs = load(save)
    h = p == gold[:, None]
    idn = inputs == gold
    assert idn.sum() == 60
    new = h & ~h[:, :3].any(1)[:, None]
    names = "base instruct mean scaled_base scaled_instruct".split()
    rows = [
        "method,sort,reverse,hits,identity_hits,changed_hits,wrong_copies,exclusive,wins_vs_mean,losses_vs_mean,ties_vs_mean"
    ]
    for j, name in enumerate(names):
        a = h[:, j]
        m = h[:, 2]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        a[:90].sum(),
                        a[90:].sum(),
                        a.sum(),
                        a[idn].sum(),
                        a[~idn].sum(),
                        ((p[:, j] == inputs) & ~idn).sum(),
                        new[:, j].sum(),
                        (a & ~m).sum(),
                        (~a & m).sum(),
                        (a == m).sum(),
                    ],
                )
            )
        )
    draws = np.random.default_rng(259).integers(30, size=(30000, 30))
    report = {}
    for j in (3, 4):
        d = (h[:, j, None].astype(int) - h[:, :3]).reshape(2, 30, 3, 3).mean((0, 2))
        delta = d[draws].mean(1)
        report[names[j]] = dict(
            passed=bool(
                h[:, j].sum() >= h[:, :3].sum(0).max() + 2 and new[:, j].sum() >= 2
            ),
            ci95_vs_originals=np.quantile(delta, [0.025, 0.975], axis=0).T.tolist(),
            positive_groups=(d > 0).sum(0).tolist(),
        )
    report["oracle"] = int(h.any(1).sum())
    for f, s in {
        "summary.json": json.dumps(report, indent=2),
        "results.csv": "\n".join(rows) + "\n",
    }.items():
        if save:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
    print(*rows, report, sep="\n")


if __name__ == "__main__":
    main()
