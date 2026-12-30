from design import dates as factorial
import numpy as np


def variants(prompt):
    lines = prompt.splitlines()
    month, day = lines[-1][:5].split("-")
    m, d = map(list, zip(*(line[:5].split("-") for line in lines[:-1])))
    target = d.index(day)
    a, b = [k for k in range(4) if m[k] != month and d[k] != day]
    return m, d, target, a, b


def dates(seed):
    rng = np.random.default_rng(19301)
    for q, y in list(factorial(seed))[4::6]:
        m, d, t, a, b = variants(q)
        if rng.integers(2):
            a, b = b, a
        for i, j in [(t, a), (a, b)]:
            x = m.copy()
            x[i], x[j] = x[j], x[i]
            yield (
                "".join(f"{v}-{u} => {u}/{v}\n" for v, u in zip(x, d))
                + q.splitlines()[-1],
                y,
            )
