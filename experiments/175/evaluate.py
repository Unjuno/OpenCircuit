import sys
from fit import load, fit, predict, Path, json, np


def report():
    lock = json.loads(Path("lock.json").read_text())
    replay = fit(load("train"), load("dev"))
    for key, v in replay.items():
        if key == "choice":
            assert lock[key] == v
        else:
            np.testing.assert_allclose(lock[key], v, rtol=0, atol=1e-10)
    x = load("test")
    pred = predict(x[:, 14:], lock)
    take = pred > 0
    names = ["14M", "31M", "70M", "equal", "intact", "always", "inverse", "gate"]

    def paths(y):
        return np.column_stack(
            [
                y[:, :6],
                np.where(take, y[:, 6], y[:, 4]),
                np.where(take, y[:, 5], y[:, 4]),
            ]
        ).reshape(288, 3, 8)

    loss = paths(x[:, :7]).mean(1)
    hits = paths(x[:, 7:14]).prod(1)
    novel = int(hits[~hits[:, :7].any(1), 7].sum())
    out = dict(
        selected=lock["choice"],
        novel=novel,
        tokens=int(take.sum()),
        predicted_gain=pred.mean(),
        realized_gain=(x[:, 4] - x[:, 5]).mean(),
    )
    draws = np.random.default_rng(17501).integers(24, size=(20000, 24))
    rows = ["method,nll,ppl,em,gate_rescue,gate_harm"]
    for i, name in enumerate(names):
        d = hits[:, 7] - hits[:, i]
        m = loss[:, i].mean()
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        m,
                        np.exp(m),
                        int(hits[:, i].sum()),
                        (d > 0).sum(),
                        (d < 0).sum(),
                    ],
                )
            )
        )
    for label, y in [("nll_gain", -loss), ("em", hits)]:
        ci = {}
        for i, name in enumerate(names[:-1]):
            d = (y[:, 7] - y[:, i]).reshape(24, 12).mean(1)
            ci[name] = [
                d.mean(),
                *np.quantile(d[draws].mean(1), [0.025 / 7, 1 - 0.025 / 7]),
            ]
        out[label] = dict(
            mean_lo_hi=ci,
            passes=bool(
                lock["choice"] == "gate"
                and all(v[1] > 1e-12 for v in ci.values())
                and (label != "em" or novel)
            ),
        )
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
        print(s)
