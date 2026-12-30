from pathlib import Path
import json, numpy as np


def examples():
    cfg = json.loads(Path("config.yaml").read_text())
    rng = np.random.default_rng(cfg["seed"])
    demos = cfg["demonstrations"]
    prefix = "".join(f"{a} + {b} = {a + b}\n" for a, b in demos)
    for carry in (False, True):
        bank = [
            (a, b)
            for a in range(10, 50)
            for b in range(a, 100 - a)
            if (a % 10 + b % 10 >= 10) == carry
            and [a, b] not in demos
            and [b, a] not in demos
        ]
        for i in rng.choice(len(bank), cfg["per_stratum"], replace=False):
            a, b = bank[i]
            if rng.integers(2):
                a, b = b, a
            yield prefix + f"{a} + {b} =", f" {a + b}", carry
