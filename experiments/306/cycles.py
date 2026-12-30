from pathlib import Path
import numpy as np, json

cfg = json.loads(Path("config.yaml").read_text())


def examples():
    starts = np.random.default_rng(cfg["seed"]).permutation(np.arange(10, 75))[
        : cfg["starts"]
    ]
    for start in starts:
        for d in cfg["steps"]:
            a = [int(start) + i * d for i in range(6)]
            yield (
                start,
                d,
                a[3] // 10 != a[5] // 10,
                " " + ", ".join(map(str, a[:4])) + ",",
                " " + ", ".join(map(str, a[4:])),
            )


def rule(q):
    a = list(map(int, q[:-1].split(",")))
    d = a[-1] - a[-2]
    return f" {a[-1] + d}, {a[-1] + 2 * d}"


def encode(name):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file("/tmp/" + name + "/tokenizer.json")
    ids = lambda s: tok.encode(s, add_special_tokens=False).ids
    rows = []
    for _, _, _, q, y in examples():
        assert ids(q + y) == ids(q) + ids(y)
        assert (len(ids(q)), len(ids(y))) == (
            (16, 7) if name.startswith("Smol") else (8, 3)
        )
        rows.append(ids(q + y))
    return rows
