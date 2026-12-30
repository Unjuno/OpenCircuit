import numpy as np
from pathlib import Path
import json
from tokenizers import Tokenizer

tok = Tokenizer.from_file("/tmp/SmolLM2-135M/tokenizer.json")
old = list(Path("/tmp").glob("[0-9]*.txt"))
assert old


def clean(s):
    return " ".join(s.casefold().split())


previous = "\n".join(clean(f.read_text(errors="replace")) for f in old)
samples = set()
for i in json.loads(Path("config.yaml").read_text())["books"]:
    text = Path(f"/tmp/books94/{i}.txt").read_text(encoding="utf-8-sig")
    body = text.split("*** START OF", 1)[1].split("\n", 1)[1].split("*** END OF", 1)[0]
    ids = tok.encode(body, add_special_tokens=False).ids
    for j in np.linspace(len(ids) * 0.1, len(ids) * 0.9, 16, dtype=int):
        sample = clean(tok.decode(ids[j : j + 23]))
        assert sample not in previous and sample not in samples
        samples.add(sample)
print(len(old), len(samples))
