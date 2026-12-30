from lists import np, json, Path, triples, examples
import sys
from collections import Counter


def select(strings, input_digits, inventory=True, support=True):
    expected = Counter(map(str, input_digits))
    valid = [Counter(c for c in s if c.isdigit()) == expected for s in strings]
    best = max(
        range(3),
        key=lambda j: (
            valid[j] and inventory,
            strings.count(strings[j]) if support else 0,
            j,
        ),
    )
    return best, valid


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
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    ops = ["sort", "reverse"]
    x = np.vstack(
        [np.loadtxt(k + ".csv", delimiter=",", dtype=int) for k in ops]
    ).reshape(142, 4, 9)
    a, base, avg = decoded("SmolLM2-135M", [x[:, 0], x[:, 1], x[:, 3]], save)
    b, inst = decoded("SmolLM2-135M-Instruct", [x[:, 0], x[:, 2]], save)
    gold = np.array([y for k in ops for q, y in examples(k)])
    np.testing.assert_array_equal(a, gold)
    np.testing.assert_array_equal(b, gold)
    arms = dict(base=base, instruct=inst, average=avg)
    for k, inv, support in [
        ("combined", True, True),
        ("inventory", True, False),
        ("majority", False, True),
    ]:
        pred = []
        for strings, digits in zip(zip(base, inst, avg), triples() * 2):
            j, _ = select(list(strings), digits, inv, support)
            pred.append(strings[j])
        arms[k] = np.array(pred)
    hit = {k: v == gold for k, v in arms.items()}
    rows = ["arm,hits,sort,reverse,rescue_vs_average,harm_vs_average"]
    for k, h in hit.items():
        ref = hit["average"]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        k,
                        h.sum(),
                        h[:71].sum(),
                        h[71:].sum(),
                        (h & ~ref).sum(),
                        (ref & ~h).sum(),
                    ],
                )
            )
        )
    names = ["base", "instruct", "average"]
    delta = np.column_stack(
        [(hit["combined"].astype(int) - hit[k]).reshape(2, 71).mean(0) for k in names]
    )
    sims = delta[np.random.default_rng(24802).integers(71, size=(20000, 71))].mean(1)
    ci = np.quantile(sims, [0.025 / 3, 1 - 0.025 / 3], axis=0)
    out = dict(
        passed=bool((ci[0] > 0).all()),
        oracle=int(np.any([hit[k] for k in names], axis=0).sum()),
        contrasts=dict(zip(names, np.column_stack([delta.mean(0), ci.T]).tolist())),
    )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    save = "--save" in sys.argv
    for name, s in zip(["results.csv", "summary.json"], report(save)):
        if save:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
