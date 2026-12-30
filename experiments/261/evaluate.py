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
    ).reshape(180, 4, 9)
    gold, *p = decoded("SmolLM2-135M-Instruct", x.transpose(1, 0, 2), save)
    assert list(gold) == [y for k in ops for _, y in examples(k)]
    return gold, np.array(p).T, np.array(list(map(str, triples() * 2)))


def main():
    save = "--save" in sys.argv
    gold, p, inputs = load(save)
    old = np.vstack(
        [
            np.loadtxt("../259/" + op + ".csv", delimiter=",", dtype=int)
            for op in ["sort", "reverse"]
        ]
    ).reshape(180, 6, 9)
    now = np.vstack(
        [
            np.loadtxt(op + ".csv", delimiter=",", dtype=int)
            for op in ["sort", "reverse"]
        ]
    ).reshape(180, 4, 9)
    np.testing.assert_array_equal(old[:, [0, 4]], now[:, :2])
    prev = decoded("../259/SmolLM2-135M-Instruct", old.transpose(1, 0, 2), False)
    np.testing.assert_array_equal(prev[0], gold)
    absent = ~(np.array(prev[1:]).T == gold[:, None]).any(1)
    changed = inputs != gold
    hits = p == gold[:, None]
    rows = [
        "arm,sort,reverse,total,changed,exclusive_changed,rescue,harm,changed_output"
    ]
    for name, a, s in zip(["host", "import", "random"], hits.T, p.T):
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        a[:90].sum(),
                        a[90:].sum(),
                        a.sum(),
                        a[changed].sum(),
                        a[absent & changed].sum(),
                        (a & ~hits[:, 0]).sum(),
                        (~a & hits[:, 0]).sum(),
                        (s != p[:, 0]).sum(),
                    ],
                )
            )
        )

    def gain(h):
        return int(h[:, 1].sum() - h[:, [0, 2]].sum(0).max())

    passed = (
        min(gain(hits), gain(hits[changed])) >= 2
        and hits[absent & changed, 1].sum() >= 2
    )
    draws = np.random.default_rng(261).integers(30, size=(30000, 30))
    d = (
        (hits[:, 1, None].astype(int) - hits[:, [0, 2]])
        .reshape(2, 30, 3, 2)
        .mean((0, 2))
    )
    stats = dict(
        passed=bool(passed),
        ci95_vs_host_random=np.quantile(
            d[draws].mean(1), [0.025, 0.975], axis=0
        ).T.tolist(),
    )
    for f, s in {
        "summary.json": json.dumps(stats, indent=2),
        "results.csv": "\n".join(rows) + "\n",
    }.items():
        if save:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
    print(*rows, stats, sep="\n")


if __name__ == "__main__":
    main()
