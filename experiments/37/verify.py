import csv, json


def read(name):
    with open(name + ".csv") as f:
        return list(csv.DictReader(f))


rows = read("audit")[640:]
names = list(rows[0])
q = read("choices")
assert len(rows) == len(q) == 384
hits = {}
for k in names + ["native", "full"]:
    paths = [names.index(k)] * 384 if k in names else [int(r[k]) for r in q]
    if k in ["native", "full"]:
        assert set(paths) <= set([0, 1, 2, 3 if k == "native" else 4])
    hits[k] = {
        i
        for i in range(192)
        if all(rows[j][names[paths[j]]] == "1" for j in (2 * i, 2 * i + 1))
    }
seen = set.union(*(hits[k] for k in names[:3]))
for row in read("results"):
    y = hits[row["policy"]]
    assert [len(y), len(y - hits["14m"]), len(hits["14m"] - y), len(y - seen)] == list(
        map(int, list(row.values())[1:5])
    )
assert (
    json.load(open("environment.json"))["frozen"]
    == json.load(open("../11/environment.json"))["frozen_before_and_after"]
)
print("Head effect choices and paired counts verified")
