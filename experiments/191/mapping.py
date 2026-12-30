from tokenizers import Tokenizer
import json
from pathlib import Path

tok = Tokenizer.from_file("/tmp/14/tokenizer.json")
ids = {
    f"{k:02}": tok.encode(f" {k:02}", add_special_tokens=False).ids
    for k in range(1, 29)
}
assert all(len(v) == 1 for v in ids.values())
Path("numbers.json").write_text(json.dumps({k: v[0] for k, v in ids.items()}))
