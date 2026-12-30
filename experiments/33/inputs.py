import sys
import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, "../23")
from tables import crossed


def generate(seed, n):
    tok = Tokenizer.from_file("/tmp/14/tokenizer.json")
    base = crossed(seed)[: n * 8].reshape(n, 4, 2, 19)[:, 0]
    cols = [0, 5, 10, 15]
    out = []
    for words in [
        "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen",
        "book time work note game star road town room hand head sign face park line team",
    ]:
        ids = np.array([tok.encode(" " + w).ids for w in words.split()])
        assert ids.shape == (16, 1)
        a = base.copy()
        a[:, :, cols] = ids.flatten()[
            np.searchsorted(np.unique(base[:, :, cols]), base[:, :, cols])
        ]
        out.append(a)
    rows = np.stack(out, 1)
    assert np.array_equal(rows[:, :, 0, 17:], rows[:, :, 0, 2:4])
    assert np.array_equal(rows[:, :, 1, 17:], rows[:, :, 1, 12:14])
    assert all(
        tok.encode(tok.decode(r.tolist())).ids == r.tolist()
        for r in rows.reshape(-1, 19)
    )
    return rows
