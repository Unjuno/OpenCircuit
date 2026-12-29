import sys, runpy, numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, "../23")
import tables

generate = tables.crossed
words = [
    "a b c d e f g h i j k l m n o p",
    "A B C D E F G H I J K L M N O P",
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen",
    "book time work note game star road town room hand head sign face park line team",
]


def fresh():
    tok = Tokenizer.from_file("/tmp/14/tokenizer.json")
    old = generate(32)[:1024].reshape(128, 4, 2, 19)[:, 0]
    variants = []
    for s in words:
        tokens = [tok.encode(" " + w).ids for w in s.split()]
        assert all(len(w) == 1 for w in tokens)
        ids = np.array(tokens).flatten()
        assert len(set(ids) - set(old[:, :, 17:].flatten())) == 16
        v = old.copy()
        idx = [0, 5, 10, 15]
        orig = np.unique(old[:, :, idx])
        v[:, :, idx] = ids[np.searchsorted(orig, old[:, :, idx])]
        variants.append(v)
    rows = np.stack(variants, 1).reshape(-1, 19)
    assert all(tok.encode(tok.decode(r.tolist())).ids == r.tolist() for r in rows)
    return rows


if __name__ == "__main__":
    tables.crossed = fresh
    runpy.run_path("../23/run.py", run_name="__main__")
