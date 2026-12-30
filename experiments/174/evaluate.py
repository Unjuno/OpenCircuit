import numpy as np, json
from pathlib import Path
import sys


def load(split):
    n = 192 if split == "train" else 288
    assert json.loads(Path("../171/choice.json").read_text()) == json.loads(
        Path("choice.json").read_text()
    )
    env = json.loads(Path(split + "_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt(split + ".csv", delimiter=",", skiprows=1)
    assert a.shape == (n, 59) and np.isfinite(a).all()
    z = a[:, :54].reshape(n, 9, 6)
    p = z[:, :, :3]
    loss = z[:, :, 3:]
    assert (
        np.isin(p, [0, 1]).all()
        and (np.diff(p, axis=2) <= 0).all()
        and (loss >= 0).all()
    )
    for j, w in enumerate(
        [[1 / 3] * 3, json.loads(Path("../154/choice.json").read_text())[0]], 3
    ):
        ref = -np.log(np.einsum("nit,i->nt", np.exp(-loss[:, :3]), w))
        np.testing.assert_allclose(loss[:, j], ref, rtol=0, atol=1e-8)
    return p, loss, a[:, 54:]


def report(split):
    books = 16 if split == "train" else 24
    p, loss, extra = load(split)
    h = p[:, :, 2]
    names = [
        "14M",
        "31M",
        "70M",
        "mix",
        "intact",
        "earlier",
        "last",
        "additive",
        "all",
    ]
    draws = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(books, size=(20000, books))
    rows = ["method,p1,p2,em,all_rescue,all_harm,nll,ppl"]
    out = dict(
        novel=int(h[~h[:, :8].any(1), 8].sum()),
        centered_rms=extra[:, :3].mean(),
        changes=int(extra[:, 3].sum()),
        repeats=int(extra[:, 4].sum()),
    )
    for i, name in enumerate(names):
        d = h[:, 8] - h[:, i]
        m = loss[:, i].mean()
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        *p[:, i].sum(0).astype(int),
                        (d > 0).sum(),
                        (d < 0).sum(),
                        m,
                        np.exp(m),
                    ],
                )
            )
        )
    for label, y in [("nll_gain", -loss.mean(2)), ("em", h)]:
        ci = {}
        for i, name in enumerate(names[:-1]):
            d = (y[:, 8] - y[:, i]).reshape(books, 12).mean(1)
            ci[name] = [
                d.mean(),
                *np.quantile(d[draws].mean(1), [0.025 / 8, 1 - 0.025 / 8]),
            ]
        out[label] = dict(
            mean_lo_hi=ci,
            passes=bool(
                all(v[1] > 1e-12 for v in ci.values())
                and (label != "em" or out["novel"])
            ),
        )
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    for split in ("train", "test"):
        for f, s in report(split).items():
            if split == "train":
                f = "train_" + f
            if "--save" in sys.argv:
                Path(f).write_text(s)
            assert Path(f).read_text() == s
            print(s)
