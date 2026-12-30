"""Check prompt separation and legacy windows without reading test scores."""

import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

cfg = json.loads(Path("config.yaml").read_text())
tok = Tokenizer.from_file("/tmp/SmolLM2-135M/tokenizer.json")
first = json.loads(Path("../134/config.yaml").read_text())["dev"]
seen = set()
for split in ["train", "calval", "test"]:
    for i in cfg[split]:
        if split == "train":
            d, _ = json.loads(Path("../150/sources.json").read_text())[str(i)]
            f = Path(f"/tmp/books{d}/{i}.txt")
        elif split == "calval":
            f = Path(f"/tmp/{i}.txt")
        else:
            d = 105 if i in first else 117
            f = Path(f"/tmp/books{d}/{i}.txt")
        text = (
            f.read_text(encoding="utf-8-sig")
            .split("*** START OF", 1)[1]
            .split("\n", 1)[1]
            .split("*** END OF", 1)[0]
        )
        ids = tok.encode(text, add_special_tokens=False).ids
        n = len(ids)
        for k in range(12):
            j = int((k + (0.92 if split == "train" else 0.63)) * n / 12)
            key = tuple(ids[j : j + 7])
            assert key not in seen
            seen.add(key)
            if split == "test":
                for a in np.linspace(0.15 * n, 0.85 * n, 4, dtype=int):
                    assert j + 10 <= a - 3 or j >= a + 64, (i, j, a)
                if i in first:
                    for count in [8, 16]:
                        for a in np.linspace(0.1 * n, 0.9 * n, count, dtype=int):
                            assert j + 10 <= a or j >= a + 23, (i, j, a)
assert len(seen) == 672
print(len(seen))
