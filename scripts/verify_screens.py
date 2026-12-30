"""Recount screens from public binary hit records using sets only."""

import csv, json
from pathlib import Path


def check(phase, books):
    folder = Path("experiments") / str(phase)
    summary = json.loads((folder / "summary.json").read_text())
    with (folder / "audit.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (folder / "results.csv").open() as f:
        table = list(csv.DictReader(f))
    assert len(rows) == 1024 and len(table) == (26 if phase == 15 else 30)
    passes = []
    for j, book in enumerate(books):
        chunk = rows[j * 512 : (j + 1) * 512]
        assert all(set(row.values()) <= {"0", "1"} for row in chunk)
        hits = {
            key: {i for i, r in enumerate(chunk) if r[key] == "1"} for key in chunk[0]
        }
        mean = hits["mean"]
        old = set.union(*[s for k, s in hits.items() if "_" not in k])
        arms = [s for k, s in hits.items() if k.endswith("_transfer")]
        controls = [
            s for k, s in hits.items() if k.endswith(("_unrelated", "_attenuate"))
        ]
        if phase == 15:
            native = list(hits.values())
            old = set.union(*native[:3])
            arms, controls = native[3:7], native[7:]
        assert len(arms) == 4 and len(controls) == (6 if phase == 15 else 8)
        novel = set.union(*arms) - old
        unique = novel - set.union(*controls)
        assert summary[book] == dict(
            eligible=512 - len(old),
            exclusive=len(novel),
            beyond_controls=len(unique),
            duplicate_exclusive=sum(sum(i in a for a in arms) > 1 for i in novel),
            oracle=len(mean.union(*arms)),
            control_oracle=len(mean.union(*controls)),
        )
        passes.append(len(novel) >= 2 and bool(unique))
        records = [r for r in table if r["book"] == book]
        assert {r["path"] for r in records} == set(hits)
        for r in records:
            y = hits[r["path"]]
            assert [int(r[k]) for k in ("hits", "rescue", "harm", "exclusive")] == list(
                map(len, [y, y - mean, mean - y, y - old])
            )
    assert all(passes) == summary["advance"]
    print(phase, "verified", passes)


if __name__ == "__main__":
    check(13, ["1661", "98"])
    check(14, ["74", "174"])
    check(15, ["35", "219"])
