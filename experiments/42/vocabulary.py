from pathlib import Path
import json
import numpy as np
from tokenizers import Tokenizer


def shift(rows):
    tok = Tokenizer.from_file("/tmp/14/tokenizer.json")
    words = json.loads(Path("config.yaml").read_text())["words"]
    ids = np.array(
        [[tok.encode(" " + w).ids for w in group.split()] for group in words]
    )
    assert ids.shape == (3, 16, 1)
    assert len(set(ids.flatten()) - set(rows.flatten())) == 48
    x = rows.copy()
    for tokens, cols in zip(
        ids[:, :, 0], [[0, 5, 10, 15], [2, 7, 12, 17], [3, 8, 13, 18]]
    ):
        old = np.unique(rows[:, :, cols])
        assert len(old) == 16
        x[:, :, cols] = tokens[np.searchsorted(old, rows[:, :, cols])]
    assert np.array_equal(x[:, 0, 17:], x[:, 0, 2:4])
    assert np.array_equal(x[:, 1, 17:], x[:, 1, 12:14])
    assert all(
        tok.encode(tok.decode(r.tolist())).ids == r.tolist() for r in x.reshape(-1, 19)
    )
    return x
