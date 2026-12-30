import numpy as np
from original import dates as legacy


def tables(cfg):
    seen = {
        q[:-8] for seed, n in [(19601, 240), (19801, 480)] for q, _ in legacy(seed, n)
    }
    result = {}
    for j, (split, count) in enumerate(cfg["counts"].items()):
        rng = np.random.default_rng(cfg["seed"] + 10 * j)
        result[split] = []
        while len(result[split]) < count:
            months = rng.choice(range(1, 13), 4, replace=False)
            days = rng.choice(range(13, 29), 4, replace=False)
            k = rng.integers(4)
            p = "".join(
                f"{i:02}-{d:02} => {d:02}/{i:02}\n" for i, d in zip(months, days)
            )
            if p in seen:
                continue
            seen.add(p)
            order = [k] + [i for i in range(4) if i != k]
            result[split].append(
                [
                    (
                        p + f"{months[i]:02}-{days[k]:02} =>",
                        f" {days[k]:02}/{months[i]:02}",
                    )
                    for i in order
                ]
            )
    return result
