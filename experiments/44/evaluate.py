import csv, json, sys, io
from pathlib import Path
import numpy as np


def opportunities(query):
    reference = query[:, :3].any(1)
    extra = query[:, 3] & ~reference

    def count(mask):
        return int(mask.reshape(-1, 2).all(1).sum())

    return dict(
        native_oracle=count(reference),
        plus_selected=count(reference | extra),
        new_queries=int(extra.sum()),
        selected_alone_required=count(query[:, 3]) - count(query[:, 3] & reference),
        new_queries_beyond_control=int((extra & ~query[:, 4]).sum()),
    )


def evaluate():
    data = np.loadtxt("audit.csv", delimiter=",", skiprows=1)
    assert data.shape == (256, 10) and np.isfinite(data).all()
    assert np.isin(data[:, ::2], [0, 1]).all()
    query = data[:, ::2].astype(bool)
    h = query.reshape(128, 2, 5).all(1)
    nll = data[:, 1::2].reshape(128, 2, 5).mean(1)
    draws = np.random.default_rng(4401).integers(128, size=(20000, 128))
    out = opportunities(query)
    out["passed"] = True
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "path",
            "paired",
            "rescued_vs_instruct",
            "lost_vs_instruct",
            "query_hits",
            "mean_nll",
            "nll_minus_selected",
            "lower",
            "upper",
        ]
    )
    for i, name in enumerate(["base", "instruct", "mean", "selected", "control"]):
        d = nll[:, i] - nll[:, 3]
        lo, hi = np.quantile(d[draws].mean(1), [0.025 / 4, 1 - 0.025 / 4])
        if i != 3 and (lo <= 0 or h[:, 3].sum() <= h[:, i].sum()):
            out["passed"] = False
        w.writerow(
            [
                name,
                h[:, i].sum(),
                (h[:, i] & ~h[:, 1]).sum(),
                (~h[:, i] & h[:, 1]).sum(),
                query[:, i].sum(),
                nll[:, i].mean(),
                d.mean(),
                lo,
                hi,
            ]
        )
    return out, f.getvalue()


if __name__ == "__main__":
    out, table = evaluate()
    if "--save" in sys.argv:
        Path("summary.json").write_text(json.dumps(out, indent=2))
        Path("results.csv").write_text(table)
    assert Path("results.csv").read_text() == table
    assert json.loads(Path("summary.json").read_text()) == out
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    print(out)
