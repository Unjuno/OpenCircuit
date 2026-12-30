from shifted import data, np, match
from tokenizers import Tokenizer


def make(model="31"):
    tok = Tokenizer.from_file("/tmp/" + model + "/tokenizer.json")
    a = np.vstack([data(tok, k) for k in range(28601, 28611)])
    assert (
        len(
            {
                tuple(sorted(map(tuple, r)))
                for r in a[:, :30].reshape(-1, 5, 6)[:, :, 2:5]
            }
        )
        == 400
    )
    return a


if __name__ == "__main__":
    np.savetxt("tables.csv", make(), delimiter=",", fmt="%d")
