from pathlib import Path
import numpy as np, json


def make(seed=None):
    c = json.loads(Path("config.yaml").read_text())
    rng = np.random.default_rng(c["seed"] if seed is None else seed)
    for i in range(c["groups"]):
        keys = rng.choice(c["keys"].split(), 4, replace=False)
        words = rng.choice(c["words"].split(), 12, replace=False).reshape(4, 3)
        values = [" " + " ".join(a) for a in words]
        q = (
            "".join(" " + k + " =" + v + ";" for k, v in zip(keys, values))
            + " "
            + keys[i % 4]
            + " ="
        )
        yield q, values[i % 4]


def data(tok, seed=None):
    ids = lambda s: tok.encode(s, add_special_tokens=False).ids
    records = list(make(seed))
    assert all(
        len(ids(q)) == 26 and len(ids(y)) == 3 and ids(q + y) == ids(q) + ids(y)
        for q, y in records
    )
    return np.array([ids(q + y) for q, y in records])


def match(x):
    suffix = x[:, -2:]
    matches = np.stack([(x[:, j : j + 2] == suffix).all(1) for j in range(0, 24, 6)], 1)
    assert (matches.sum(1) == 1).all()
    return matches
