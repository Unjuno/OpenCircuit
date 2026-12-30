import numpy as np
from tokenizers import Tokenizer


def data(seed=22):
    tok = Tokenizer.from_file("/tmp/14/tokenizer.json")

    def ids(words):
        tokens = [tok.encode(" " + w).ids for w in words.split()]
        assert all(len(row) == 1 for row in tokens)
        return [row[0] for row in tokens]

    keys = ids("A B C D E F G H I J K L M N O P")
    colors = ids(
        "red blue green black white yellow brown orange purple pink gray gold silver dark light bright"
    )
    nouns = ids(
        "dog cat bird fish car tree house book sun moon star road rock ball boat chair"
    )
    assert len(set(keys + colors + nouns)) == 48
    if seed != 20:
        old = set(keys + colors + nouns)
        keys = ids("a b c d e f g h i j k l m n o p")
        colors = ids(
            "large small long short tall high low deep soft hard warm cold fast slow old young"
        )
        nouns = ids(
            "bear lion tiger horse sheep mouse lake ocean river sky mountain city village wall door window"
        )
        assert len(set(keys + colors + nouns) - old) == 48
    rng = np.random.default_rng(seed)
    rows = []
    seen = set()
    for fmt, n in [(0, 128), (1, 128), (0, 256), (1, 256)]:
        sep, end = [tok.encode(s).ids for s in ((" =", "\n") if fmt else (":", ","))]
        assert len(sep) == len(end) == 1
        for _ in range(n):
            table = list(
                zip(*(rng.choice(v, 3, replace=False) for v in (keys, colors, nouns)))
            )
            signature = tuple(sorted(table))
            assert signature not in seen
            seen.add(signature)
            prompt = sum(([k, *sep, c, w, *end] for k, c, w in table), [])
            for k, c, w in (table[0], table[2]):
                rows.append(prompt + [k, *sep, c, w])
    x = np.array(rows)
    assert x.shape == (1536, 19)
    assert np.array_equal(x[::2, 17:], x[::2, 2:4])
    assert np.array_equal(x[1::2, 17:], x[1::2, 12:14])
    return x


def crossed(seed=23):
    base = data(seed)[:1024]
    idx = [0, 2, 3, 5, 7, 8, 10, 12, 13]

    def signatures(rows):
        return {tuple(sorted(map(tuple, r.reshape(3, 3)))) for r in rows[::2, idx]}

    assert len(signatures(base)) == 512
    assert not signatures(base) & signatures(data(22))
    tok = Tokenizer.from_file("/tmp/14/tokenizer.json")
    forms = []
    for sep in [":", " ="]:
        for end in [",", "\n"]:
            a = base.copy()
            a[:, [1, 6, 11, 16]] = tok.encode(sep).ids
            a[:, [4, 9, 14]] = tok.encode(end).ids
            forms.append(a.reshape(512, 2, 19))
    return np.stack(forms, axis=1).reshape(-1, 19)
