import json, csv, io, sys
from pathlib import Path
import numpy as np
from policy import select


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    data = np.loadtxt("audit.csv", delimiter=",", skiprows=1)
    assert data.shape == (896, 12)
    test = data[384:, :8]
    q, p, r = np.loadtxt("choices.csv", delimiter=",", skiprows=1).T
    cut = json.loads(Path("fit.json").read_text())["cut"]
    assert np.array_equal(q, select(r - p, cut))
    h = test[:, ::2].astype(bool)
    nll = test[:, 1::2]
    actions = {
        k: np.full(512, i)
        for i, k in enumerate(["base", "instruct", "mean", "transfer"])
    }
    actions["gated"] = q.astype(int)
    idx = np.arange(512)
    hits = {k: h[idx, d].reshape(-1, 2).all(1) for k, d in actions.items()}
    b = hits["base"]
    draws = np.random.default_rng(4901).integers(256, size=(20000, 256))
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "path paired rescued lost query_hits transfer_queries mean_nll exclusive".split()
    )
    intervals = {}
    for k, d in actions.items():
        y = hits[k]
        w.writerow(
            [
                k,
                y.sum(),
                (y & ~b).sum(),
                (~y & b).sum(),
                h[idx, d].sum(),
                (d == 3).sum(),
                nll[idx, d].mean(),
                (y & ~(b | hits["instruct"] | hits["mean"])).sum(),
            ]
        )
        if k != "gated":
            delta = hits["gated"].astype(int) - y
            intervals[k] = np.quantile(
                delta[draws].mean(1), [0.025 / 4, 1 - 0.025 / 4]
            ).tolist()
    oracle = lambda ids: int(h[:, ids].any(1).reshape(-1, 2).all(1).sum())
    out = dict(
        intervals=intervals,
        native_oracle=oracle([0, 1, 2]),
        expanded_oracle=oracle([0, 1, 2, 3]),
        two_action_oracle=oracle([0, 3]),
        passed=bool(
            min(z[0] for z in intervals.values()) > 0
            and (b & ~hits["gated"]).sum() < (b & ~hits["transfer"]).sum()
        ),
    )
    if "--save" in sys.argv:
        Path("summary.json").write_text(json.dumps(out, indent=2))
        Path("results.csv").write_text(f.getvalue())
    assert Path("results.csv").read_text() == f.getvalue()
    assert json.loads(Path("summary.json").read_text()) == out
    print(out)


if __name__ == "__main__":
    main()
