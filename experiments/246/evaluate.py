from lists import np, json, Path, examples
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


def vote(row):
    return max(row, key=row.count)


def report(save):
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    )
    ops = ["sort", "reverse"]

    def load(root, n):
        return np.vstack(
            [
                np.loadtxt(Path(root) / (k + ".csv"), delimiter=",", dtype=int)
                for k in ops
            ]
        ).reshape(96, 4, n)

    x = load("../245", 9)
    y = load(".", 7)
    gold = np.array([s for k in ops for q, s in examples(k)])
    arms = {}
    for path, data, i, k in [
        ("SmolLM2-135M-Instruct", x, 2, "instruct"),
        ("SmolLM2-135M", x, 1, "base"),
        ("70", y, 2, "py70"),
        ("14", y, 1, "py14"),
    ]:
        ref, h, avg = decoded(path, [data[:, 0], data[:, i], data[:, 3]], save)
        np.testing.assert_array_equal(ref, gold)
        arms[k] = h
        if i == 1:
            arms[k + "_avg"] = avg
    arms["vote"] = np.array(
        [
            vote(list(row))
            for row in zip(*[arms[k] for k in ["instruct", "base", "py70", "py14"]])
        ]
    )
    hit = {k: v == gold for k, v in arms.items()}
    sm = hit["base"] | hit["instruct"] | hit["base_avg"]
    py = hit["py14"] | hit["py70"] | hit["py14_avg"]
    rows = ["arm,sort,reverse,total,beyond_smol_union"]
    for k, h in hit.items():
        rows.append(f"{k},{h[:48].sum()},{h[48:].sum()},{h.sum()},{(h & ~sm).sum()}")
    out = dict(
        beyond=int((py & ~sm).sum()),
        route=bool((py & ~sm).sum() >= 4),
        oracle=int((py | sm).sum()),
    )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    save = "--save" in sys.argv
    for name, s in zip(["results.csv", "summary.json"], report(save)):
        if save:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
