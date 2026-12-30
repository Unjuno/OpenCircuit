import json, csv
from pathlib import Path
import numpy as np


def main():
    n = json.load(open("config.yaml"))["test"]
    with open("audit.csv") as f:
        rows = list(csv.DictReader(f))
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    assert len(rows) == 14 * n and len(arms) == 7
    data = {}
    for k in arms:
        for kind in ("number", "noun"):
            r = [x for x in rows if x["arm"] == k and x["kind"] == kind]
            assert list(map(lambda a: int(a["table"]), r)) == list(range(n))
            data[k, kind] = np.array([[int(x["paired"]), float(x["logp"])] for x in r])
    with open("results.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["kind", "arm", "hits", "rescued", "lost", "mean_logp", "gain"])
        for (k, kind), a in data.items():
            d = a - data["base", kind]
            w.writerow(
                [
                    kind,
                    k,
                    int(a[:, 0].sum()),
                    (d[:, 0] > 0).sum(),
                    (d[:, 0] < 0).sum(),
                    a[:, 1].mean(),
                    d[:, 1].mean(),
                ]
            )
    idx = np.random.default_rng(33).integers(n, size=(20000, n))

    def estimate(x):
        return dict(
            mean=x.mean(),
            interval=np.quantile(x[idx].mean(1), [0.0025, 0.9975]).tolist(),
        )

    report = {}
    for k, s in [("best", 1), ("worst", -1)]:
        comparisons = {
            c: estimate(s * (data[k, "number"][:, 0] - data[c, "number"][:, 0]))
            for c in ["base", k + "_random", k + "_rotate"]
        }
        gain, noun = [
            data[k, kind][:, 1] - data["base", kind][:, 1]
            for kind in ("number", "noun")
        ]
        report[k] = dict(
            passed=all(v["interval"][0] > 0 for v in comparisons.values()),
            signed_em=comparisons,
            log_gain=estimate(gain),
            interaction=estimate(gain - noun),
        )
    Path("summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
