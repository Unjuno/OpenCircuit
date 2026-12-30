import numpy as np
from original import dates as development


def dates(seed):
    used = {q.splitlines()[-1][:5] for q, y in development(19001)}
    rng = np.random.default_rng(seed)
    for m in range(1, 13):
        for d in range(13, 29):
            if f"{m:02}-{d:02}" in used:
                continue
            for _ in range(4):
                months = list(
                    rng.choice([i for i in range(1, 13) if i != m], 4, replace=False)
                )
                days = list(
                    rng.choice([i for i in range(13, 29) if i != d], 4, replace=False)
                )
                i, j = rng.choice(4, 2, replace=False)
                months[i] = m
                days[j] = d
                prefix = "".join(
                    f"{a:02}-{b:02} => {b:02}/{a:02}\n" for a, b in zip(months, days)
                )
                yield prefix + f"{m:02}-{d:02} =>", f" {d:02}/{m:02}"
