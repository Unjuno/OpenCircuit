import csv, json


def read(file):
    with open(file + ".csv") as f:
        return list(csv.DictReader(f))


a = read("audit")
choices = read("choices")
assert len(a) == len(choices) == 2048
names = list(a[0])


def correct(i, k):
    return all(int(a[j][names[int(choices[j][k])]]) for j in [2 * i, 2 * i + 1])


wins = {k: {i for i in range(1024) if correct(i, k)} for k in choices[0]}
ref = wins["separator"]
seen = wins["mean"] | wins["14m"] | wins["31m"]
for r in read("results"):
    k = r["policy"]
    y = wins[k]
    assert [int(v) for v in list(r.values())[1:]] == [
        sum(i % 4 == j for i in y) for j in range(4)
    ] + [
        len(y),
        len(y - ref),
        len(ref - y),
        len(y - seen),
        sum(a[k] != a["separator"] for a in choices),
    ]
assert (
    json.load(open("environment.json"))["frozen"]
    == json.load(open("../23/environment.json"))["frozen"]
)
print("Phase 26 paired hits and overrides verified")
fit = list(csv.DictReader(open("../23/audit.csv")))[:1536]
for fmt in range(4):
    best = max(
        [2, 3, 4, 6],
        key=lambda j: sum(
            fit[i][names[j]] == fit[i + 1][names[j]] == "1"
            for i in range(2 * fmt, 1536, 8)
        ),
    )
    assert all(
        int(r["format_only"]) == best
        for i, r in enumerate(choices)
        if i % 8 // 2 == fmt
    )
