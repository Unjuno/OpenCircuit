from pathlib import Path
from tokenizers import Tokenizer
import json, time, hashlib
from collections import defaultdict


def offsets(n, phase):
    if phase == 134:
        import numpy as np

        v = np.linspace(0.15 * n, 0.85 * n, 4, dtype=int)
        return [a + 7 * (b - a) // 16 for a, b in zip(v, v[1:])]
    fractions = {136: [0.37], 137: [0.37], 139: [0.81], 141: [0.12, 0.24, 0.53, 0.67]}[
        phase
    ]
    return [int((k + f) * n / 12) for k in range(12) for f in fractions]


def report():
    tok = Tokenizer.from_file("/tmp/14/tokenizer.json")
    width = json.loads(Path("config.yaml").read_text())["cue_tokens"]
    sets = defaultdict(set)
    for phase in (134, 136, 137, 139, 141):
        cfg = json.loads(Path(f"../{phase}/config.yaml").read_text())
        for split in ["dev", "test"]:
            source = (
                (105 if split == "dev" else 117)
                if phase == 134
                else 94
                if phase == 136
                else 137
            )
            hashes = json.loads(Path(f"../{source}/sources.json").read_text())
            for book in cfg[split]:
                p = Path("/tmp") if source == 137 else Path(f"/tmp/books{source}")
                f = p / f"{book}.txt"
                assert hashlib.sha256(f.read_bytes()).hexdigest() == hashes[str(book)]
                body = (
                    f.read_text(encoding="utf-8-sig")
                    .split("*** START OF", 1)[1]
                    .split("\n", 1)[1]
                    .split("*** END OF", 1)[0]
                )
                ids = tok.encode(body, add_special_tokens=False).ids
                for j in offsets(len(ids), phase):
                    sets[f"{phase}_{split}"].add(tuple(ids[j : j + width]))
    target = sets.pop("141_test")
    assert len(target) == 768
    rows = ["split,unique,shared"] + [
        f"{k},{len(v)},{len(v & target)}" for k, v in sets.items()
    ]
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(
            dict(
                unique=len(target),
                shared=len(target.intersection(set.union(*sets.values()))),
            )
        ),
    }


if __name__ == "__main__":
    t = time.perf_counter()
    for f, s in report().items():
        Path(f).write_text(s)
    Path("environment.json").write_text(
        json.dumps(dict(seconds=time.perf_counter() - t, updates=0, model_calls=0))
    )
