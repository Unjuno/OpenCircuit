"""Recount phases 28–30 from the public decision files."""

import csv, json
from pathlib import Path

root = Path("experiments")


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def outcomes(data, choices):
    assert len(data) == len(choices)
    keys = list(data[0])
    out = {}
    for k in choices[0]:
        out[k] = {
            j // 2
            for j in range(0, len(data), 2)
            if all(data[i][keys[int(choices[i][k])]] == "1" for i in (j, j + 1))
        }
    return out


def check28(phase, audit):
    actions = rows(root / phase / "choices.csv")
    paths = list(audit[0])
    # Histogram paired action codes at each format. Average exactly over
    # all possible source tables for each destination.
    from collections import Counter

    summary = json.load(open(root / "28/summary.json"))[phase]
    total = 0
    for fmt in range(4):
        starts = range(fmt * 2, len(actions), 8)
        c = Counter(
            (int(actions[i]["hybrid"]), int(actions[i + 1]["hybrid"])) for i in starts
        )
        total += sum(
            n
            for i in starts
            for (a, b), n in c.items()
            if audit[i][paths[a]] == audit[i + 1][paths[b]] == "1"
        )
    assert total / 256 == summary["expected"]


def check(phase):
    h = rows(root / phase / "audit.csv")
    if phase != "30":
        check28(phase, h)
    folder = root / ("30" if phase == "30" else "29")
    actions = rows(folder / ("choices.csv" if phase == "30" else f"choices{phase}.csv"))
    y = outcomes(h[512:], actions)
    table = [r for r in rows(folder / "results.csv") if r.get("phase", phase) == phase]
    assert len(table) == len(y)
    for row in table:
        name = row["method"]
        hits = y[name]
        assert [
            int(row[k])
            for k in ("colon_comma", "colon_newline", "equals_comma", "equals_newline")
        ] == [sum(j % 4 == k for j in hits) for k in range(4)]
        assert len(hits) == int(row["total"])
        assert len(hits - y["original"]) == int(row["rescued_vs_original"])
        assert len(y["original"] - hits) == int(row["lost_vs_original"])
        assert sum(r[name] != r["separator"] for r in actions) == int(row["overrides"])
        if phase == "30":
            assert len(hits - y["14m"] - y["31m"] - y["mean"]) == int(row["exclusive"])
    print("Verified decisions on phase", phase)


if __name__ == "__main__":
    for phase in ("25", "26", "30"):
        check(phase)
