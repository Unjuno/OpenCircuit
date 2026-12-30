import numpy as np, json
from pathlib import Path


def draws():
    heads = json.loads(Path("../317/lock.json").read_text())["selected"]
    result = []
    for seed in json.loads(Path("config.yaml").read_text())["seeds"]:
        rng = np.random.default_rng(seed)
        d = []
        for l in sorted(set(i // 9 for i in heads)):
            pool = [i for i in range(l * 9, l * 9 + 9) if i not in heads]
            d.extend(
                rng.choice(
                    pool, sum(i // 9 == l for i in heads), replace=False
                ).tolist()
            )
        result.append(d)
    return result
