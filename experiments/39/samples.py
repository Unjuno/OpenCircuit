import numpy as np


def signatures(rows):
    return {
        tuple(sorted(map(tuple, r.reshape(3, 3))))
        for r in rows[:, 0, [0, 2, 3, 5, 7, 8, 10, 12, 13]]
    }


def abstract(rows):
    a = rows.copy()
    for idx in ([0, 5, 10, 15], [2, 7, 12, 17], [3, 8, 13, 18]):
        u = np.unique(a[:, :, idx])
        assert len(u) == 16
        a[:, :, idx] = np.searchsorted(u, a[:, :, idx])
    return signatures(a)


def fresh(generate, seeds):
    seen = set()
    for seed in range(20, 39):
        rng = np.random.default_rng(seed)
        for _ in range(768):
            seen.add(
                tuple(
                    sorted(zip(*(rng.choice(16, 3, replace=False) for _ in range(3))))
                )
            )
    # Also verify disjointness after the phase 33 sorted-key remapping.
    previous = set()
    for seed in range(32, 39):
        previous.update(abstract(generate(seed, 512)[:, 1]))
    result = []
    for seed in seeds:
        a = generate(seed, 512)[:, 1]
        sig = abstract(a)
        assert len(sig) == 512 and not sig & previous
        rng = np.random.default_rng(seed)
        raw = {
            tuple(sorted(zip(*(rng.choice(16, 3, replace=False) for _ in range(3)))))
            for _ in range(512)
        }
        assert len(raw) == 512 and not raw & seen
        previous.update(sig)
        seen.update(raw)
        result.append(a)
    return np.concatenate(result)
