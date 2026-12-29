import csv, json
from pathlib import Path


def read(name):
    with open(name + ".csv") as f:
        return list(csv.DictReader(f))


selection = json.loads(Path("selection.json").read_text())
for name, sign in [("best", 1), ("worst", -1)]:
    scores = {i: s[0] for i, s in enumerate(selection["dev"])}
    top = sorted(scores, key=lambda i: (-sign * scores[i], i))[:3]
    chosen = min(top, key=lambda i: (-sign * selection["validation"][str(i)][0], i))
    assert chosen == selection["selected"][name]
audit = read("audit")
rows = read("results")
assert len(rows) == 14


def events(k, kind):
    return {
        r["table"]
        for r in audit
        if r["arm"] == k and r["kind"] == kind and r["paired"] == "1"
    }


for r in rows:
    base = events("base", r["kind"])
    hit = events(r["arm"], r["kind"])
    assert [len(hit), len(hit - base), len(base - hit)] == [
        int(r[k]) for k in ("hits", "rescued", "lost")
    ]
env = json.load(open("environment.json"))
assert (
    env["frozen"]
    in json.load(open("../11/environment.json"))["frozen_before_and_after"]
)
print("Verified selected IDs, paired counts and donor fingerprint")
