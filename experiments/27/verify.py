import json, csv

with open("audit.csv") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 1280


def hits(chunk):
    return {
        k: {
            j // 2
            for j in range(0, len(chunk), 2)
            if chunk[j][k] == chunk[j + 1][k] == "1"
        }
        for k in chunk[0]
    }


val = hits(rows[:256])
test = hits(rows[256:])
selected = max(["instruct_swap", "base_swap"], key=lambda k: len(val[k]))
s = json.load(open("summary.json"))
assert selected == s["selected"]
assert s["validation"] == list(map(len, val.values()))
mean = test["mean"]
seen = mean | test["base"] | test["instruct"]
with open("results.csv") as f:
    table = list(csv.DictReader(f))
assert len(table) == 11
for r in table:
    k = r["path"]
    y = test[k]
    numbers = [sum(i % 4 == j for i in y) for j in range(4)] + [len(y)]
    numbers += [sum(int(t[k]) for t in rows[256 + j :: 2]) for j in range(2)]
    numbers += [len(y - mean), len(mean - y), len(y - seen)]
    assert numbers == list(map(int, list(r.values())[1:]))
print("SmolLM2 validation direction and test counts verified")
