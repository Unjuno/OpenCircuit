import numpy as np, json
from pathlib import Path
from tokenizers import Tokenizer


def make(n="31"):
    c = json.loads(Path("config.yaml").read_text())
    rng = np.random.default_rng(c["seed"])
    tok = Tokenizer.from_file("/tmp/" + n + "/tokenizer.json")
    rows = []
    for i in range(c["n"]):
        cycle = rng.choice(c["words"].split(), 10, replace=False)
        repeat = cycle[i % 5 : i % 5 + 6]
        row = tok.encode(" " + " ".join([*cycle, *repeat])).ids
        assert len(row) == 16
        rows.append(row)
    return np.array(rows)


if __name__ == "__main__":
    np.savetxt("tables.csv", make(), delimiter=",", fmt="%d")
