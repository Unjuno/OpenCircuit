import numpy as np


def dates(seed, count=480):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        months = rng.choice(range(1, 13), 4, replace=False)
        days = rng.choice(range(13, 29), 4, replace=False)
        k = rng.integers(4)
        p = "".join(f"{i:02}-{j:02} => {j:02}/{i:02}\n" for i, j in zip(months, days))
        for m in months:
            if m != months[k]:
                yield p + f"{m:02}-{days[k]:02} =>", f" {days[k]:02}/{m:02}"
