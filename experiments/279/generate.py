from shifted import data, np, match
from tokenizers import Tokenizer


def make():
    tok = Tokenizer.from_file("/tmp/31/tokenizer.json")
    x = data(tok)

    def sig(a):
        return {
            tuple(sorted(map(tuple, r))) for r in a[:, :24].reshape(-1, 4, 6)[:, :, 2:5]
        }

    assert len(sig(x)) == 96
    for n in [268, 270, 271, 277, 278]:
        assert not sig(x) & sig(
            np.loadtxt(f"../{n}/tables.csv", delimiter=",", dtype=int)
        )
    out = []
    for r, j in zip(x, match(x[:, :26]).argmax(1)):
        for i in range(2):
            out.append(
                np.r_[np.roll(r[:24].reshape(4, 6), i - j, axis=0).flatten(), r[24:]]
            )
    x = np.array(out)
    y = np.array([tok.encode("\n" + tok.decode(r.tolist())).ids for r in x])
    np.testing.assert_equal(y[:, 1:], x)
    assert len(set(y[:, 0])) == 1
    return y


if __name__ == "__main__":
    np.savetxt("tables.csv", make(), delimiter=",", fmt="%d")
