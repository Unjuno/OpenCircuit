import csv, json


def read(name):
    with open(name + ".csv") as f:
        return list(csv.DictReader(f))


rows = read("audit")[2048:]
choices = read("choices")
assert len(choices) == len(rows) == 2048
paths = list(rows[0])
events = {}
for name in choices[0]:
    q = [int(r[name]) for r in choices]
    if name in ("single", "router"):
        assert set(q) <= ({2, 3, 4} if name == "single" else {2, 3, 4, 6})
    if name == "separator":
        assert q == [6, 6, 4, 4, 6, 6, 4, 4] * 256
    events[name] = {
        i
        for i in range(1024)
        if all(rows[j][paths[q[j]]] == "1" for j in (2 * i, 2 * i + 1))
    }
base = events["mean"]
seen = base | events["14m"] | events["31m"]
for r in read("results"):
    y = events[r["policy"]]
    assert [int(v) for v in list(r.values())[1:9]] == [
        sum(i % 4 == j for i in y) for j in range(4)
    ] + [len(y), len(y - base), len(base - y), len(y - seen)]


def change(s):
    return sum(1 if j % 2 else -1 for j in s)


assert (change(events["prior31"]) - change(events["prior14"])) / 512 == json.load(
    open("summary.json")
)["interaction"]
assert (
    json.load(open("environment.json"))["frozen"]
    == json.load(open("../11/environment.json"))["frozen_before_and_after"]
)
print("Crossed counts and donor interaction verified")
