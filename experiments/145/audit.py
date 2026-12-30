from pathlib import Path
from tokenizers import Tokenizer
import json, hashlib, re, runpy, time

offsets = runpy.run_path("../144/run.py")["offsets"]


def audit():
    tok = Tokenizer.from_file("/tmp/14/tokenizer.json")
    records = []
    for phase, split, folder in [
        (134, "dev", 105),
        (134, "test", 117),
        (136, "dev", 94),
        (136, "test", 94),
        (137, "test", 137),
        (145, "test", 145),
    ]:
        root = Path(f"../{phase}")
        hashes = json.loads(Path(f"../{folder}/sources.json").read_text())
        for i in json.loads((root / "config.yaml").read_text())[split]:
            digest = hashes[str(i)]
            d = folder
            if phase == 145:
                d, digest = digest
            f = (Path("/tmp") if d == 137 else Path(f"/tmp/books{d}")) / f"{i}.txt"
            assert hashlib.sha256(f.read_bytes()).hexdigest() == digest
            text = f.read_text(encoding="utf-8-sig")
            author = re.search(r"^Author: (.*)", text, re.M)[1].strip().casefold()
            body = (
                text.split("*** START OF", 1)[1]
                .split("\n", 1)[1]
                .split("*** END OF", 1)[0]
            )
            ids = tok.encode(body, add_special_tokens=False).ids
            phases = (
                [137, 139, 141] if phase == 137 else [141 if phase == 145 else phase]
            )
            cues = {tuple(ids[j : j + 7]) for p in phases for j in offsets(len(ids), p)}
            records.append((phase == 145, i, author, cues))
    old, new = [
        [(i, a, c) for flag, i, a, c in records if flag == b] for b in (False, True)
    ]
    prior = set.union(*(r[2] for r in old))
    current = set.union(*(r[2] for r in new))
    return dict(
        books=len(new),
        authors=len({a for _, a, _ in new}),
        shared_ids=len({r[0] for r in old} & {r[0] for r in new}),
        shared_authors=len({r[1] for r in old} & {r[1] for r in new}),
        prior_cues=len(prior),
        unique_cues=len(current),
        shared_cues=len(prior & current),
    )


if __name__ == "__main__":
    t = time.perf_counter()
    r = audit()
    r["seconds"] = time.perf_counter() - t
    Path("audit.json").write_text(json.dumps(r, indent=2))
    print(r)
