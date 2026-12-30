import csv, json
import numpy as np

audit = np.loadtxt("audit.csv", delimiter=",", skiprows=1, dtype=int)
assert audit.shape == (1024, 11)
truth = audit[:, 1:7].astype(bool)
base = truth[:, 2]
with open("results.csv") as f:
    results = list(csv.DictReader(f))
assert len(results) == 10
for i, r in enumerate(results):
    q = np.full(len(base), i) if i < 6 else audit[:, i + 1]
    y = truth[np.arange(len(base)), q]
    assert (
        y.sum() == int(r["correct"]) == base.sum() + int(r["rescue"]) - int(r["harm"])
    )
    assert (y & ~truth[:, :3].any(1)).sum() == int(r["exclusive"])
    assert (q != 2).sum() == int(r["nonmean"])
assert (
    json.load(open("environment.json"))["frozen"]
    == json.load(open("../11/environment.json"))["frozen_before_and_after"]
)
print("All ten policy counts and donor fingerprints match")
