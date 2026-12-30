from shifted import data, np, match
from tokenizers import Tokenizer


def make(n="31"):
    tok = Tokenizer.from_file("/tmp/" + n + "/tokenizer.json")
    x = np.vstack([data(tok, k) for k in range(29101, 29111)])

    def sig(a):
        return {
            tuple(sorted(map(tuple, r))) for r in a[:, :24].reshape(-1, 4, 6)[:, :, 2:5]
        }

    assert len(sig(x)) == 240
    for k in (268, 270, 271, 277, 278, 279, 281):
        old = np.loadtxt(f"../{k}/tables.csv", delimiter=",", dtype=int)
        assert not sig(old[:, -29:]) & sig(x)
    return x


if __name__ == "__main__":
    np.savetxt("tables.csv", make(), delimiter=",", fmt="%d")
