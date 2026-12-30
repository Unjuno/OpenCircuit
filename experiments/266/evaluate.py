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
    ).reshape(180, 7, 9)
    gold, *p = decoded("SmolLM2-135M-Instruct", x.transpose(1, 0, 2), save)
    assert list(gold) == [y for k in ops for _, y in examples(k)]
    return gold, np.array(p).T, np.array(list(map(str, triples() * 2)))


def previous(n):
    path = Path("../" + str(n))
    raw = np.vstack(
        [
            np.loadtxt(path / (op + ".csv"), delimiter=",", dtype=int)
            for op in ("sort", "reverse")
        ]
    ).reshape(180, -1, 9)
    return np.array(
        decoded(str(path / "SmolLM2-135M-Instruct"), raw.transpose(1, 0, 2), False)
    ).T


def paired():
    gold, p, x = load("--save" in sys.argv)
    a, b = previous(259), previous(261)
    np.testing.assert_array_equal(a[:, [0, 4]], b[:, :2])
    np.testing.assert_array_equal(gold, a[:, 0])
    assert (
        json.loads(Path("environment.json").read_text())["lengths"]
        == json.loads(Path("../259/environment.json").read_text())["lengths"]
    )
    return gold, np.stack([np.column_stack([a[:, 1:5], b[:, 2:]]), p]), x


def main():
    gold, p, x = paired()
    h = p == gold[None, :, None]
    changed = x != gold
    assert changed.sum() == 120
    names = "base instruct mean host import random".split()
    rows = [
        "arm,old_total,new_total,old_changed,new_changed,new_sort,new_reverse,gained,lost,output_different,new_wrong_copies"
    ]
    for i, name in enumerate(names):
        a, b = h[:, :, i]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        a.sum(),
                        b.sum(),
                        a[changed].sum(),
                        b[changed].sum(),
                        b[:90].sum(),
                        b[90:].sum(),
                        (b & ~a).sum(),
                        (a & ~b).sum(),
                        (p[0, :, i] != p[1, :, i]).sum(),
                        ((p[1, :, i] == x) & changed).sum(),
                    ],
                )
            )
        )
    gain = (h[:, :, 4:5].astype(int) - h[:, :, [3, 5]]) * changed[None, :, None]
    totals = gain.sum(1)
    rep = np.array([max(r, key=r.count) for r in triples()] * 2)
    digits = ["digit,changed,old_vs_host,old_vs_random,new_vs_host,new_vs_random"]
    for i in range(10):
        m = rep == i
        digits.append(
            ",".join(map(str, [i, changed[m].sum(), *gain[:, m].sum(1).flatten()]))
        )
    shift = (gain[1] - gain[0]).reshape(2, 30, 3, 2).sum((0, 2)) / 4
    draws = np.random.default_rng(266).integers(30, size=(30000, 30))
    stats = dict(
        passed=bool((totals > 0).all()),
        net_changed_vs_host_random=totals.tolist(),
        shift_ci95=np.quantile(shift[draws].mean(1), [0.025, 0.975], axis=0).T.tolist(),
    )
    for f, s in {
        "summary.json": json.dumps(stats, indent=2),
        "results.csv": "\n".join(rows) + "\n",
        "digits.csv": "\n".join(digits) + "\n",
    }.items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
    print(*rows, stats, sep="\n")


if __name__ == "__main__":
    main()
