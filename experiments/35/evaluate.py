import csv, json
from pathlib import Path
import numpy as np


def main():
    with open("audit.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3072
    h = {}
    with open("results.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "kind",
                "arm",
                "first_query",
                "last_query",
                "paired",
                "rescued",
                "lost",
                "mean_logp",
            ]
        )
        for kind in ["noun", "number"]:
            for k in ["base", "first", "second", "both", "rotate", "random"]:
                sub = [r for r in rows if r["kind"] == kind and r["arm"] == k]
                assert [(int(r["table"]), r["query"]) for r in sub] == [
                    (i, q) for i in range(128) for q in ["first", "last"]
                ]
                a = np.array([int(r["hit"]) for r in sub]).reshape(128, 2)
                h[kind, k] = a.prod(1)
                d = h[kind, k] - h[kind, "base"]
                w.writerow(
                    [
                        kind,
                        k,
                        *a.sum(0),
                        h[kind, k].sum(),
                        (d > 0).sum(),
                        (d < 0).sum(),
                        np.mean([float(r["logp"]) for r in sub]),
                    ]
                )
    idx = np.random.default_rng(35).integers(128, size=(20000, 128))

    def estimate(d):
        return dict(
            mean=d.mean(), interval=np.quantile(d[idx].mean(1), [0.005, 0.995]).tolist()
        )

    controls = {
        k: estimate(h["noun", k] - h["noun", "both"])
        for k in ["base", "rotate", "random"]
    }
    report = dict(
        controls=controls,
        passed=all(r["interval"][0] > 0 for r in controls.values()),
        excess_first_damage=estimate(h["noun", "second"] - h["noun", "first"]),
        excess_noun_damage=estimate(
            h["noun", "base"]
            - h["noun", "both"]
            - h["number", "base"]
            + h["number", "both"]
        ),
    )
    Path("summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
