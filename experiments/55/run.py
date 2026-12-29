import sys, runpy
import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, "../39")
import samples

original = samples.fresh


def variants(generate, seeds):
    x = original(
        generate, [3901, 3902, 4101, 4102, 4201, 4202, 4801, 5101, 5201, *seeds]
    )[-512:]

    def sig(seed, n):
        rng = np.random.default_rng(seed)
        return {
            tuple(sorted(zip(*(rng.choice(16, 3, replace=False) for _ in range(3)))))
            for _ in range(n)
        }

    for k in (4301, 4401, 4701, 4901):
        assert not sig(seeds[0], 512) & sig(k, 448)
    y = x.copy()
    tok = Tokenizer.from_file("/tmp/14/tokenizer.json")
    for cols, word in [([1, 6, 11, 16], " ="), ([4, 9, 14], "\n")]:
        (token,) = tok.encode(word).ids
        y[:, :, cols] = token
    assert all(
        tok.encode(tok.decode(r.tolist())).ids == r.tolist() for r in y.reshape(-1, 19)
    )
    assert np.array_equal(x[:, :, 17:], y[:, :, 17:])
    return np.concatenate([x, y])


samples.fresh = variants
runpy.run_path("../39/run.py", run_name="__main__")
