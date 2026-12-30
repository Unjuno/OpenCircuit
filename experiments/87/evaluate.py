import json, sys, time
from pathlib import Path
import numpy as np


def partition(choices, hit):
    exact = hit.all(-1)
    independent = choices.any(-1)
    same = choices.all(-2).any(-1)
    oracle = independent.all(-1)
    assert not (same & ~oracle).any()
    return np.stack(
        [same, oracle, exact & oracle & ~same, exact & ~oracle, oracle & ~exact],
        axis=-1,
    )


def main():
    start = time.monotonic()
    cfg = json.loads(Path("config.yaml").read_text())
    a = np.loadtxt("../82/audit.csv", delimiter=",", skiprows=1, dtype=int)
    assert np.array_equal(a[:, 8], np.tile([0, 2], 1024))
    hits = (a[:, :7] == a[:, 8, None]).reshape(256, 4, 2, 7)
    self_hit = hits[..., 3]
    assert self_hit.all(-1).sum() == 355
    csv = "alternatives,same_oracle,query_oracle,recombinable,required,losses,new_queries,missed_queries\n"
    for count, name in [(2, "donors"), (3, "donors_and_mean")]:
        choices = hits[..., :count]
        p = partition(choices, self_hit)
        possible = choices.any(-1)
        csv += (
            ",".join(
                map(
                    str,
                    [
                        name,
                        *p.sum((0, 1)),
                        (self_hit & ~possible).sum(),
                        (~self_hit & possible).sum(),
                    ],
                )
            )
            + "\n"
        )
    d = self_hit.all(-1).mean(1) - p[..., 1].mean(1)
    ix = np.random.default_rng(cfg["seed"]).integers(256, size=(cfg["draws"], 256))
    ci = np.quantile(d[ix].mean(1), [0.025, 0.975]).tolist()
    out = dict(estimate=float(d.mean()), interval=ci, passed=ci[0] > 0)
    if "--save" in sys.argv:
        Path("results.csv").write_text(csv)
        Path("summary.json").write_text(json.dumps(out, indent=2))
        Path("environment.json").write_text(
            json.dumps(
                dict(
                    numpy=np.__version__,
                    seconds=time.monotonic() - start,
                    model_calls=0,
                    updated=0,
                ),
                indent=2,
            )
        )
    assert (
        Path("results.csv").read_text() == csv
        and json.loads(Path("summary.json").read_text()) == out
    )
    print(out, csv)


if __name__ == "__main__":
    main()
