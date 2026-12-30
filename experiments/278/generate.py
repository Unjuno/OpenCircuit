from shifted import data, np, match
from tokenizers import Tokenizer


def make():
    x = data(Tokenizer.from_file("/tmp/31/tokenizer.json"))
    old = np.vstack(
        [
            np.loadtxt(f"../{i}/tables.csv", delimiter=",", dtype=int)
            for i in (268, 270, 271, 277)
        ]
    )

    def signatures(a):
        return {
            tuple(sorted(tuple(v) for v in r))
            for r in a[:, :24].reshape(-1, 4, 6)[:, :, 2:5]
        }

    assert len(signatures(x)) == 96 and not signatures(x) & signatures(old)
    out = []
    for r, j in zip(x, match(x[:, :26]).argmax(1)):
        for i in range(4):
            out.append(
                np.r_[np.roll(r[:24].reshape(4, 6), i - j, axis=0).flatten(), r[24:]]
            )
    return np.array(out)


if __name__ == "__main__":
    np.savetxt("tables.csv", make(), delimiter=",", fmt="%d")
