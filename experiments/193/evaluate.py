import json, sys
from pathlib import Path
from dates import dates, variants, factorial, np


def report():
    env = json.loads(Path("train_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    )
    old = np.loadtxt("../191/train.csv", delimiter=",", skiprows=1).reshape(
        120, 6, 13, 9
    )[:, 4]
    z = np.loadtxt("train.csv", delimiter=",", skiprows=1).reshape(120, 2, 13, 9)
    assert np.isfinite(z).all() and np.isin(z[:, :, :, 3:6], [0, 1]).all()
    ids = json.loads(Path("months.json").read_text())

    def months(rows):
        return np.array(
            [ids[m[t]] for m, d, t, a, b in (variants(q) for q, y in rows)]
        )[:, None]

    before = months(list(factorial(19001))[4::6])
    after = months(list(dates(19001))[::2])
    assert (before != after).all()
    eligible = old[:, :, 8] == before
    change = eligible & (z[:, 0, :, 8] == after)
    sham = eligible & (z[:, 1, :, 8] == after)
    draws = np.random.default_rng(19301).integers(120, size=(20000, 120))
    names = [
        "base",
        "donor",
        "mean",
        *[f"{s}{h}" for s in ["positive", "negative"] for h in [1, 6, 13, 18, 23]],
    ]
    rows = ["method,eligible,tracked,sham,net,lo,hi,exchange_em,sham_em"]
    passed = True
    for i, name in enumerate(names):
        diff = change[:, i].astype(float) - sham[:, i]
        ci = np.quantile(diff[draws].mean(1), [0.0125, 0.9875])
        if i < 2 and ci[0] <= 0:
            passed = False
        em = z[:, :, i, 3:6].all(2).sum(0)
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        eligible[:, i].sum(),
                        change[:, i].sum(),
                        sham[:, i].sum(),
                        diff.mean(),
                        *ci,
                        *em,
                    ],
                )
            )
        )
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(dict(passes=passed), indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
