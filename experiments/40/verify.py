import csv, json, sys
from pathlib import Path

audit = list(csv.DictReader(open("../39/audit.csv")))[640:]
q = list(csv.DictReader(open("../39/choices.csv")))


def hit(j, a):
    return list(audit[j].values())[int(a)] == "1"


expected = {
    i
    for i in range(1024)
    if all(hit(j, q[j]["full"]) for j in (2 * i, 2 * i + 1))
    and any(not any(hit(j, a) for a in [0, 1, 2, 3, 5]) for j in (2 * i, 2 * i + 1))
}
seen = set()
fixed = set()
free = set()
for t, j, c, l, h, m, n in list(csv.reader(open("results.csv")))[1:]:
    t, j, c = map(int, (t, j, c))
    assert c == hit(t * 2 + j, 5) and (t, j) not in seen
    seen.add((t, j))
    if c:
        continue
    l, h, m, n = map(float, (l, h, m, n))
    if max(l, m) > min(h, n):
        fixed.add(t)
    if l > h or m > n:
        free.add(t)
assert seen == {(t, j) for t in expected for j in range(2)}
out = dict(
    total=len(expected),
    impossible_per_query=sorted(fixed),
    impossible_per_token=sorted(free),
)
if "--save" in sys.argv:
    Path("summary.json").write_text(json.dumps(out, indent=2))
assert out == json.load(open("summary.json"))
print(out)
