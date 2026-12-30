from pathlib import Path
import numpy as np, json

cfg = json.loads(Path("config.yaml").read_text())


def cases(n):
    perm = np.random.default_rng(cfg["seed"]).permutation(np.arange(10, 75))
    used = [int(x) for x in perm[cfg["skip"] :] if x >= 16][: cfg["starts"]]
    starts = sorted(set(range(10, 85)) - set(perm[:16]) - set(used))
    assert len(starts) == 35
    for s in starts:
        f = lambda a, b: " " + ", ".join(str(s + i * cfg["step"]) for i in range(a, b))
        yield f(4 - n, 4) + ",", f(4, 6)


def encode(name, n):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file("/tmp/" + name + "/tokenizer.json")
    ids = lambda s: tok.encode(s, add_special_tokens=False).ids
    rows = []
    for q, y in cases(n):
        assert (
            ids(q + y) == ids(q) + ids(y) and len(ids(q)) == 4 * n and len(ids(y)) == 7
        )
        rows.append(ids(q + y))
    return rows
