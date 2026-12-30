import sys, runpy
import numpy as np
from pathlib import Path

sys.path.insert(0, "../86")
source = runpy.run_path("../86/run.py")


def signatures(seed):
    rng = np.random.default_rng(seed)
    return {
        tuple(sorted(zip(*(rng.choice(16, 3, replace=False) for _ in range(3)))))
        for _ in range(768)
    }


if __name__ == "__main__":
    for k in (8601, 8801):
        assert not signatures(source["c"]["seed"]) & signatures(k)
    assert Path("ranking.py").read_bytes() == Path("../86/ranking.py").read_bytes()
    source["main"]()
