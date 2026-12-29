import sys, json, time
from collections import Counter
from pathlib import Path
import numpy as np


def counts(a):
    wrong = (a[..., 7] == 1) & (a[..., 8] == 0)
    ends = wrong & (a[..., 11] == np.array([13, 187])[None, :, None])
    return wrong, ends


def main():
    start = time.monotonic()
    c = json.loads(Path("config.yaml").read_text())
    a = np.loadtxt("../76/audit.csv", delimiter=",", skiprows=1, dtype=int).reshape(
        128, 2, 2, 2, 12
    )[:, 1]
    wrong, ends = counts(a)
    assert wrong.sum() == 346
    idx = np.random.default_rng(c["seed"]).integers(128, size=(c["draws"], 128))

    def total(x):
        return x.sum((1, 2))[idx].sum(1)

    ci = np.quantile(total(ends) / total(wrong), [0.025, 0.975]).tolist()
    out = dict(n=int(wrong.sum()), ends=int(ends.sum()), interval=ci, flag=ci[0] > 0.5)
    csv = "format,errors,terminators,most_common_id,frequency\n"
    for j, k in enumerate(["colon", "equals"]):
        token, n = Counter(a[:, j, :, 11][wrong[:, j]]).most_common(1)[0]
        csv += f"{k},{wrong[:, j].sum()},{ends[:, j].sum()},{token},{n}\n"
    if "--save" in sys.argv:
        Path("summary.json").write_text(json.dumps(out, indent=2))
        Path("results.csv").write_text(csv)
        Path("environment.json").write_text(
            json.dumps(
                dict(
                    seconds=time.monotonic() - start,
                    numpy=np.__version__,
                    updated=0,
                    model_calls=0,
                ),
                indent=2,
            )
        )
    assert (
        json.loads(Path("summary.json").read_text()) == out
        and Path("results.csv").read_text() == csv
    )
    print(out, csv)


if __name__ == "__main__":
    main()
