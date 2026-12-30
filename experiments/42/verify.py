import runpy

runpy.run_path("../41/verify.py", run_name="__main__")
import csv, json
from pathlib import Path

m = json.loads(Path("matched.json").read_text())
with open("matched.csv") as f:
    actions = [int(r["weighted_menu"]) for r in csv.DictReader(f)]
assert len(actions) == 2048 and set(actions) <= set(range(4))
with open("audit.csv") as f:
    hits = list(csv.reader(f))[641:]
with open("choices.csv") as f:
    full = [int(r["full"]) for r in csv.DictReader(f)]


def solve(a):
    return {
        i for i in range(1024) if all(hits[j][a[j]] == "1" for j in (2 * i, 2 * i + 1))
    }


a, b = solve(actions), solve(full)
assert [len(a), len(b), len(b - a), len(a - b)] == [
    m[k] for k in ("weighted_menu", "transfer_menu", "gains", "losses")
]
print("Matched margin choices verified")
