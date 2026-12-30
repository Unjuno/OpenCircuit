import numpy as np


def dates(seed):
    rng = np.random.default_rng(seed)
    days = [rng.permutation(np.arange(13, 29)) for _ in range(12)]
    for k in range(10):
        for m in range(1, 13):
            d = days[m - 1][k]
            months = rng.choice([i for i in range(1, 13) if i != m], 4, replace=False)
            demo = rng.choice(range(1, 13), 4, replace=False)
            prefix = "".join(
                f"{i:02}-{j:02} => {j:02}/{i:02}\n" for i, j in zip(months, demo)
            )
            yield prefix + f"{m:02}-{d:02} =>", f" {d:02}/{m:02}"
