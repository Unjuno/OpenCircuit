import numpy as np, json
from pathlib import Path
from tokenizers import Tokenizer


def make(n="31", seed=None):
    c = json.loads(Path("config.yaml").read_text())
    rng = np.random.default_rng(c["seed"] if seed is None else seed)
    tok = Tokenizer.from_file("/tmp/" + n + "/tokenizer.json")
    rows = []
    for i in range(100):
        cycle = rng.choice(c["words"].split(), 10, replace=False)
        repeat = cycle[i % 5 : i % 5 + 6]
        row = tok.encode(" " + " ".join([*cycle, *repeat])).ids
        assert len(row) == 16
        rows.append(row)
    return np.array(rows)


def panel(n="31"):
    return np.vstack([make(n, k) for k in range(29701, 29711)])


if __name__ == "__main__":
    np.savetxt("tables.csv", panel(), delimiter=",", fmt="%d")
