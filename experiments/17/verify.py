import csv, json
from pathlib import Path


def rows(file):
    with open(file) as f:
        return list(csv.DictReader(f))


audit = rows("audit.csv")
choices = rows("choices.csv")
results = rows("results.csv")
assert len(audit) == 2560 and len(choices) == 1024 and len(results) == 6
h = [[int(v) for v in r.values()] for r in audit[1536:]]
groups = dict(branch=[3, 4, 5, 6], native=[0, 1, 7, 8], unrelated=[9, 10, 11, 12])
stats = json.loads(Path("summary.json").read_text())["stats"]
for i, row in enumerate(results):
    key = row["policy"]
    if i < 3:
        q = [i] * 1024
    else:
        q = [int(r[key]) for r in choices]
        assert set(q) <= set(groups[key] + [2])
        assert stats[key]["oracle"] == sum(
            any(a[j] for j in groups[key] + [2]) for a in h
        )
    counts = [
        (a[j], a[j] and not a[2], a[2] and not a[j], a[j] and not any(a[:3]), j != 2)
        for a, j in zip(h, q)
    ]
    assert list(map(sum, zip(*counts))) == list(map(int, list(row.values())[1:]))
assert (
    json.load(open("environment.json"))["frozen"]
    == json.load(open("../11/environment.json"))["frozen_before_and_after"]
)
print("Phase 17 choices, counts, oracle bounds and donor hashes verified")
