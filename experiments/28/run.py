import numpy as np
import csv, json, time
from pathlib import Path


def counts(h, q):
    return (
        np.take_along_axis(h, q[..., None], axis=-1)[..., 0]
        .reshape(len(q), -1, 4, 2)
        .all(-1)
        .sum(1)
    )


def main():
    rng = np.random.default_rng(28)
    start = time.monotonic()
    summary = {}
    with open("results.csv", "w") as out:
        w = csv.writer(out)
        w.writerow(
            [
                "phase",
                "format",
                "observed",
                "separator",
                "permuted",
                "association",
                "composition",
            ]
        )
        for phase in [25, 26]:
            h = np.loadtxt(
                f"../{phase}/audit.csv", delimiter=",", dtype=int, skiprows=1
            ).reshape(1, 256, 8, 7)
            q = np.genfromtxt(
                f"../{phase}/choices.csv", delimiter=",", dtype=int, names=True
            )
            actions = q["hybrid"].reshape(256, 8)
            observed = counts(h, actions[None])[0]
            sep = counts(h, q["separator"].reshape(1, 256, 8))[0]
            with open(f"../{phase}/results.csv") as f:
                expected = {r["policy"]: int(r["total"]) for r in csv.DictReader(f)}
            assert (observed.sum(), sep.sum()) == (
                expected["hybrid"],
                expected["separator"],
            )
            perm = np.stack([rng.permutation(256) for _ in range(20000)])
            null = np.vstack([counts(h, actions[p]) for p in np.split(perm, 100)])
            # Exact expectation by exhaustive cyclic shifts, each row sees each decision once.
            exact = np.vstack(
                [counts(h, np.roll(actions, k, axis=0)[None]) for k in range(256)]
            ).mean(0)
            p = float((1 + (null.sum(1) >= observed.sum()).sum()) / 20001)
            for j, name in enumerate(
                ["colon_comma", "colon_newline", "equals_comma", "equals_newline"]
            ):
                w.writerow(
                    [
                        phase,
                        name,
                        observed[j],
                        sep[j],
                        exact[j],
                        observed[j] - exact[j],
                        exact[j] - sep[j],
                    ]
                )
            summary[phase] = dict(
                observed=int(observed.sum()),
                separator=int(sep.sum()),
                expected=exact.sum(),
                p=p,
                passes=p < 0.025,
                quantiles=np.quantile(null.sum(1), [0.025, 0.5, 0.975]).tolist(),
            )
    summary["seconds"] = time.monotonic() - start
    Path("summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
