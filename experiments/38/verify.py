import csv, json


def read(k):
    with open(k + ".csv") as f:
        return list(csv.DictReader(f))


a = read("audit")
q = read("choices")
assert len(a) == len(q) == 512
keys = list(a[0])


def correct(j, name):
    return a[j][keys[int(q[j][name])]] == "1"


wins = {
    name: {i for i in range(256) if all(correct(j, name) for j in (2 * i, 2 * i + 1))}
    for name in q[0]
}
native = {
    i
    for i in range(256)
    if all(any(a[j][k] == "1" for k in keys[:4]) for j in (2 * i, 2 * i + 1))
}
old = wins["14m"] | wins["31m"] | wins["mean"]
for r in read("results"):
    k = r["method"]
    hit = wins[k]
    used = [i for i, c in enumerate(q) if c[k] == "4"]
    if k in ["native", "feature_only"]:
        assert not used
    if k in ["action_only", "full"]:
        assert all(c[k] != "3" for c in q)
    assert list(map(int, list(r.values())[1:])) == [
        len(hit),
        len(hit - wins["14m"]),
        len(wins["14m"] - hit),
        len(hit - old),
        len(used),
        len((hit - old) & {j // 2 for j in used}),
        len(hit - native),
    ]
assert (
    json.load(open("environment.json"))["frozen"]
    == json.load(open("../37/environment.json"))["frozen"]
)
print("Verified action and feature comparisons")
