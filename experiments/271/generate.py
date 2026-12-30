import sys

sys.path.insert(0, "../268")
from tables268 import data, Path, np, match
from tokenizers import Tokenizer


def make():
    tok = Tokenizer.from_file("/tmp/31/tokenizer.json")
    x = np.vstack([data(tok, k)[:32] for k in range(27101, 27111)])
    old = np.loadtxt("../268/tables.csv", delimiter=",", dtype=int)
    allrows = np.vstack([old, x])
    assert len(set(map(tuple, allrows[:, :24]))) == len(allrows)
    assert len(
        set(map(tuple, allrows[:, :24].reshape(-1, 4, 6)[:, :, 2:5].reshape(-1, 12)))
    ) == len(allrows)
    return x


if __name__ == "__main__":
    np.savetxt("tables.csv", make(), delimiter=",", fmt="%d")
