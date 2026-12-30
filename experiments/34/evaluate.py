import csv, json
from pathlib import Path
import numpy as np


def interaction(a):
    return a["both"] - a["one"] - a["two"] + a["base"]


def main():
    with open("audit.csv") as f:
        rows = list(csv.DictReader(f))
    n = json.load(open("config.yaml"))["tables"]
    assert len(rows) == 16 * n
    reports = {}
    idx = np.random.default_rng(34).integers(n, size=(20000, n))

    def summarize(d):
        return dict(
            mean=d.mean(), interval=np.quantile(d[idx].mean(1), [0.005, 0.995]).tolist()
        )

    with open("results.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["kind", "arm", "first", "last", "paired", "rescue", "harm", "logp"])
        for kind in ["number", "noun"]:
            em, lp = {}, {}
            for k in ["base", "one", "two", "both"]:
                r = [x for x in rows if x["kind"] == kind and x["arm"] == k]
                assert [int(x["table"]) for x in r] == np.arange(n).repeat(2).tolist()
                h = np.array([int(x["hit"]) for x in r]).reshape(n, 2)
                em[k] = h.prod(1)
                lp[k] = np.array([float(x["logp"]) for x in r]).reshape(n, 2).mean(1)
                diff = em[k] - em["base"]
                w.writerow(
                    [
                        kind,
                        k,
                        *h.sum(0),
                        em[k].sum(),
                        (diff > 0).sum(),
                        (diff < 0).sum(),
                        lp[k].mean(),
                    ]
                )
            comparisons = {
                k: summarize(em["both"] - em[k]) for k in ["base", "one", "two"]
            }
            comparisons["em_interaction"] = summarize(interaction(em))
            reports[kind] = dict(
                comparisons=comparisons,
                log_interaction=summarize(interaction(lp)),
                joint_only=int(
                    (
                        (em["both"] == 1) & ((em["one"] + em["two"] + em["base"]) == 0)
                    ).sum()
                ),
            )
    reports["passed"] = all(
        v["interval"][0] > 0 for v in reports["number"]["comparisons"].values()
    )
    Path("summary.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
