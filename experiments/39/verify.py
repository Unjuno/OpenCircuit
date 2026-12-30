import csv
import json


def read(name):
    with open(name + ".csv") as f:
        return list(csv.DictReader(f))


audit = read("audit")
choices = read("choices")
assert len(audit) == 2688 and len(choices) == 2048
keys = list(audit[0])
for a, b in zip(audit[:640], read("../37/audit")):
    assert list(a.values())[:5] == list(b.values())[:5]
a = audit[640:]
allowed = dict(zip(choices[0], ["0", "1", "2", "0123", "0124", "0123", "0124", "0125"]))
assert list(allowed) == [
    "14m",
    "31m",
    "mean",
    "native",
    "action_only",
    "feature_only",
    "full",
    "control",
]
for row in choices:
    assert all(len(v) == 1 and v in allowed[k] for k, v in row.items())


def solved(options):
    return {
        i
        for i in range(1024)
        if all(
            any(a[j][keys[int(k)]] == "1" for k in options(j))
            for j in (2 * i, 2 * i + 1)
        )
    }


hits = {k: solved(lambda j: choices[j][k]) for k in allowed}
old = hits["14m"] | hits["31m"] | hits["mean"]
native = solved(lambda j: "0123")
rows = read("results")
assert [r["method"] for r in rows] == list(allowed)
for row in rows:
    k = row["method"]
    h = hits[k]
    arm = "5" if k == "control" else "4"
    other = solved(lambda j: "01234" if arm == "5" else "01235")
    assert list(map(int, list(row.values())[1:])) == [
        len(h),
        sum(i < 512 for i in h),
        sum(i >= 512 for i in h),
        len(h - hits["14m"]),
        len(hits["14m"] - h),
        len(h - old),
        sum(c[k] != "0" for c in choices),
        sum(c[k] == arm for c in choices),
        len(h - native),
        len(h - other),
    ]
assert (
    json.load(open("environment.json"))["frozen"]
    == json.load(open("../11/environment.json"))["frozen_before_and_after"]
)
print("Verified phase 39 choices and paired outcomes")
