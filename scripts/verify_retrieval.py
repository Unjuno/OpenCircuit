"""Independent table-level recount with no model or scientific dependencies."""

import csv
from pathlib import Path

for phase in [20, 21, 22]:
    root = Path("experiments") / str(phase)
    with (root / "audit.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (root / "results.csv").open() as f:
        records = list(csv.DictReader(f))
    assert len(rows) == 1024 and len(records) == len(rows[0]) * 2
    for i, fmt in enumerate(["comma", "newline"]):
        x = rows[512 * i : 512 * (i + 1)]
        first = {k: {j for j in range(256) if x[2 * j][k] == "1"} for k in x[0]}
        last = {k: {j for j in range(256) if x[2 * j + 1][k] == "1"} for k in x[0]}
        h = {k: first[k] & last[k] for k in x[0]}
        base = h["mean"]
        known = set.union(*list(h.values())[:3])
        for r in records:
            if r["format"] != fmt:
                continue
            k = r["path"]
            y = h[k]
            assert list(
                map(len, [first[k], last[k], y, y - base, base - y, y - known])
            ) == [
                int(r[j])
                for j in (
                    "first",
                    "last",
                    "hits" if phase == 20 else "paired",
                    "rescue",
                    "harm",
                    "exclusive",
                )
            ]
    print("Recounted phase", phase)
