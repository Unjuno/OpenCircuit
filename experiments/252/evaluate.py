import re
from lists import quads, examples
from lists import np, Path, json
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


def report():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    x = np.vstack(
        [np.loadtxt(k + ".csv", dtype=int, delimiter=",") for k in ["sort", "reverse"]]
    )
    assert x.shape == (128, 84)
    p = x[:, 12:].reshape(128, 6, 12)[:, [1, 3, 4, 5, 0, 2]]
    gold, *strings = decoded(
        "SmolLM2-135M-Instruct",
        [x[:, :12], *p.transpose(1, 0, 2)],
        "--save" in sys.argv,
    )
    assert list(gold) == [y for k in ("sort", "reverse") for q, y in examples(k)]
    h = np.array(strings).T == gold[:, None]
    first = p[:, :, 1] == x[:, 1, None]
    inputs = np.array(list(map(str, quads() * 2)))
    copies = (np.array(strings).T == inputs[:, None]) & ~h
    rows = [
        "arm,sort,reverse,exact,first,wrong_copy,syntax_ok,inventory_ok,rescue,harm,exclusive"
    ]
    names = "intact joint one random base mean".split()
    draws = np.random.default_rng(252).integers(64, size=(50000, 64))
    ci = {}
    for i, name in enumerate(names):
        a = h[:, i]
        s = strings[i]
        syntax = sum(
            bool(re.fullmatch(r"\[[0-9], [0-9], [0-9], [0-9]\]", r)) for r in s
        )
        inv = sum(
            sorted(filter(str.isdigit, r)) == sorted(filter(str.isdigit, b))
            for r, b in zip(s, inputs)
        )
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        a[:64].sum(),
                        a[64:].sum(),
                        a.sum(),
                        first[:, i].sum(),
                        copies[:, i].sum(),
                        syntax,
                        inv,
                        (a & ~h[:, 0]).sum(),
                        (~a & h[:, 0]).sum(),
                        (a & ~h[:, [0, 4, 5]].any(1)).sum(),
                    ],
                )
            )
        )
        delta = (h[:, 1].astype(int) - a).reshape(2, 64).mean(0)
        ci[name] = np.quantile(delta[draws].mean(1), [0.005, 0.995]).tolist()
    passed = (
        all(v[0] > 0 for k, v in ci.items() if k != "joint")
        and (h[:, 1] & ~h[:, [0, 4, 5]].any(1)).any()
        and copies[:, 1].sum() < copies[:, 0].sum()
    )
    files = {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(
            dict(
                passed=bool(passed),
                joint_minus_control_ci99=ci,
            ),
            indent=2,
        ),
    }
    for f, data in files.items():
        if "--save" in sys.argv:
            Path(f).write_text(data)
        assert Path(f).read_text() == data
    print(files["results.csv"], bool(passed))


if __name__ == "__main__":
    report()
