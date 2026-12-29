from pathlib import Path
import csv, json
import numpy as np


def contrasts(h):
    old, key, val, both = h.astype(float).T
    return dict(
        keys=(key - old + both - val) / 2,
        values=(val - old + both - key) / 2,
        interaction=both - key - val + old,
        difference=key - val,
    )


def main():
    a = np.loadtxt("audit.csv", skiprows=1, dtype=int, delimiter=",")
    assert a.shape == (1024, 7) and np.isin(a, [0, 1]).all()
    names = Path("audit.csv").read_text().splitlines()[0].split(",")
    h = a.reshape(128, 4, 2, 7).all(2)
    with open("results.csv", "w") as out:
        w = csv.writer(out)
        w.writerow(["path", "original", "keys_only", "values_only", "both"])
        for j, n in enumerate(names):
            w.writerow([n, *h[:, :, j].sum(0)])
    idx = np.random.default_rng(31).integers(128, size=(20000, 128))
    report = {}
    for k, d in contrasts(h[:, :, names.index("prior")]).items():
        report[k] = dict(
            estimate=d.mean(),
            interval=np.quantile(d[idx].mean(1), [0.025 / 4, 1 - 0.025 / 4]).tolist(),
        )
    Path("summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
