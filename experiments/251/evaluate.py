import re, runpy
from lists import triples, examples
from lists import np, Path, json
import sys


def report():
    for k in ["train", "screen"]:
        env = json.loads(Path(k + "_environment.json").read_text())
        assert (
            env["updated"] == 0
            and env["frozen"]
            == json.loads(Path("../27/environment.json").read_text())["frozen"][1]
        )
    g = np.loadtxt("gradient.csv", delimiter=",")
    z = np.array(json.loads(Path("lock.json").read_text()))
    ids = np.argsort(-abs(g), kind="stable")[:8]
    expected = np.ones((5, 270))
    shift = -np.sign(g[ids]) * 0.25
    expected[1, ids] = 1 + shift
    expected[2, ids[0]] = 1 + shift[0]
    expected[3, ids] = 1 - shift
    expected[4, np.random.default_rng(25101).choice(270, 8, replace=False)] = 1 + shift
    np.testing.assert_array_equal(z, expected)

    def read(prefix):
        return np.vstack(
            [
                np.loadtxt(prefix + k + ".csv", delimiter=",", dtype=int)
                for k in ("sort", "reverse")
            ]
        )

    x = read("screen_")
    old = read("../245/")
    np.testing.assert_array_equal(x[:, :10], read("train_"))
    np.testing.assert_array_equal(x[:, :9], old[:, :9])
    p = np.concatenate(
        [np.repeat(x[:, 9:10, None], 5, axis=1), x[:, 10:].reshape(96, 5, 8)], axis=2
    )
    np.testing.assert_array_equal(p[:, 0], old[:, 18:27])
    p = np.concatenate([p, old[:, None, 9:18], old[:, None, 27:36]], axis=1)
    decode = runpy.run_path("../248/evaluate.py")["decoded"]
    gold, *strings = decode(
        "SmolLM2-135M-Instruct", [x[:, :9], *p.transpose(1, 0, 2)], "--save" in sys.argv
    )
    assert list(gold) == [y for k in ("sort", "reverse") for q, y in examples(k)]
    h = np.array(strings).T == gold[:, None]
    first = p[:, :, 1] == x[:, 1, None]
    inputs = np.array(list(map(str, triples() * 2)))
    copies = (np.array(strings).T == inputs[:, None]) & ~h
    rows = [
        "arm,sort,reverse,exact,first,wrong_copy,syntax_ok,inventory_ok,rescue,harm,exclusive"
    ]
    names = "intact joint one opposite random base mean".split()
    draws = np.random.default_rng(251).integers(48, size=(20000, 48))
    ci = {}
    for i, name in enumerate(names):
        a = h[:, i]
        s = strings[i]
        syntax = sum(bool(re.fullmatch(r"\[[0-9], [0-9], [0-9]\]", r)) for r in s)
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
                        a[:48].sum(),
                        a[48:].sum(),
                        a.sum(),
                        first[:, i].sum(),
                        copies[:, i].sum(),
                        syntax,
                        inv,
                        (a & ~h[:, 0]).sum(),
                        (~a & h[:, 0]).sum(),
                        (a & ~h[:, [0, 5, 6]].any(1)).sum(),
                    ],
                )
            )
        )
        delta = (h[:, 1].astype(int) - a).reshape(2, 48).mean(0)
        ci[name] = np.quantile(delta[draws].mean(1), [0.025, 0.975]).tolist()
    passed = (
        h[:, 1].sum() >= 2 + np.delete(h.sum(0), 1).max()
        and (h[:, 1] & ~h[:, [0, 5, 6]].any(1)).any()
        and copies[:, 1].sum() < copies[:, 0].sum()
    )
    files = {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(
            dict(
                passed=bool(passed),
                joint_minus_control_ci95=ci,
                heads=[divmod(int(i), 9) for i in ids],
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
