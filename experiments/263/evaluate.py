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
    ).reshape(180, 3, 9)
    gold, *p = decoded("SmolLM2-135M-Instruct", x.transpose(1, 0, 2), save)
    assert list(gold) == [y for k in ops for _, y in examples(k)]
    return gold, np.array(p).T, np.array(list(map(str, triples() * 2)))


def main():
    save = "--save" in sys.argv
    gold, p, x = load(save)
    old = np.vstack(
        [
            np.loadtxt("../261/" + op + ".csv", delimiter=",", dtype=int)
            for op in ["sort", "reverse"]
        ]
    ).reshape(180, 4, 9)
    prev = decoded("../261/SmolLM2-135M-Instruct", old.transpose(1, 0, 2), False)
    np.testing.assert_array_equal(prev[0], gold)
    h = np.column_stack([prev[1], p, prev[2]]) == gold[:, None]
    changed = x != gold
    rows = ["arm,hits,changed,rescue,harm,unique_changed"]
    for i, name in enumerate(["host", "query", "output", "joint"]):
        a = h[:, i]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        a.sum(),
                        a[changed].sum(),
                        (a & ~h[:, 0]).sum(),
                        (~a & h[:, 0]).sum(),
                        (changed & a & (h.sum(1) == 1)).sum(),
                    ],
                )
            )
        )
    interaction = h.astype(int) @ np.array([1, -1, -1, 1])
    groups = interaction.reshape(2, 30, 3).mean((0, 2))
    draws = np.random.default_rng(263).integers(30, size=(30000, 30))
    ci = np.quantile(groups[draws].mean(1), [0.025, 0.975])
    stats = dict(
        passed=bool(ci[0] > 0 and (changed & h[:, 3] & (h.sum(1) == 1)).sum() >= 2),
        net_interaction=int(interaction.sum()),
        ci95=ci.tolist(),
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
