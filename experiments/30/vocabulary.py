import numpy as np
from tokenizers import Tokenizer

WORDS = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen north south east west right left main upper lower central local national public private open free movie music story song computer game phone food water air line sound code job school office"


def replace(rows, old):
    tok = Tokenizer.from_file("/tmp/14/tokenizer.json")
    ids = [tok.encode(" " + word).ids for word in WORDS.split()]
    assert all(len(a) == 1 for a in ids)
    ids = np.array(ids).flatten()
    assert len(set(ids) - set(old.flatten())) == 48
    source = rows.copy()
    for j, columns in enumerate([[0, 5, 10, 15], [2, 7, 12, 17], [3, 8, 13, 18]]):
        values = np.unique(source[:, columns])
        assert len(values) == 16
        rows[:, columns] = ids[16 * j + np.searchsorted(values, source[:, columns])]
    return rows
