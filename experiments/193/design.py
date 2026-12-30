import numpy as np
from original import dates as original

conditions = [
    (kind, order) for kind in ["low", "high", "visible"] for order in ["swap", "keep"]
]


def dates(seed):
    rng = np.random.default_rng(19101)
    for prompt, _ in original(seed):
        lines = prompt.splitlines()
        fields = [tuple(map(int, line[:5].split("-"))) for line in lines]
        m, d = fields[-1]
        months = [i for i, j in fields[:-1]]
        low = [j for i, j in fields[:-1]]
        high = list(rng.choice([j for j in range(13, 29) if j != d], 4, replace=False))
        a, b = rng.choice(4, 2, replace=False)
        for kind, order in conditions:
            mm = months.copy()
            dd = (low if kind == "low" else high).copy()
            if kind == "visible":
                mm[a] = m
                dd[b] = d

            def answer(i, j):
                return f" {j:02}/{i:02}" if order == "swap" else f" {i:02}/{j:02}"

            prefix = "".join(
                f"{i:02}-{j:02} =>{answer(i, j)}\n" for i, j in zip(mm, dd)
            )
            yield prefix + lines[-1], answer(m, d)
