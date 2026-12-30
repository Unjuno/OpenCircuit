import json
import sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr


def effects(x):
    return x[..., 3] - x[..., 4], x[..., :4].min(-1) - x[..., 4]


def report():
    env = json.loads(Path("test_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    )
    train = np.loadtxt("../171/results.csv", delimiter=",", skiprows=1)
    x = np.loadtxt("test.csv", delimiter=",", skiprows=1).reshape(288, 10, 6)
    assert np.isfinite(x).all()
    pair = json.loads(Path("../171/choice.json").read_text())
    k = train[:, :2].tolist().index(pair)
    y = np.loadtxt("../172/test.csv", delimiter=",", skiprows=1)
    ref = y[:, :54].reshape(288, 9, 6)[:, [2, 5, 6, 7, 8], 3:].mean(2)
    np.testing.assert_allclose(x[:, k, :5], ref, rtol=0, atol=1e-8)
    a, b = effects(train[:, 2:8])
    m = x.mean(0)
    c, d = effects(m)
    rng = np.random.default_rng(json.loads(Path("config.yaml").read_text())["seed"])
    book = effects(x)[0].reshape(24, 12, 10).mean(1)
    draws = rng.integers(24, size=(20000, 24))
    lo, hi = np.quantile(book[draws].mean(1), [0.0025, 0.9975], axis=0)
    rho = spearmanr(a, c).statistic
    out = dict(
        additive_gain_rank=rho,
        best_gain_rank=spearmanr(b, d).statistic,
        rms_rank=spearmanr(train[:, 7], m[:, 5]).statistic,
        rms_to_gain=spearmanr(train[:, 7], c).statistic,
        passes=bool(rho > 0 and lo[k] > 0),
    )
    rows = ["first,second,train_gain,test_gain,lo,hi,test_vs_best,test_rms"]
    for i, j, *vals in np.column_stack([train[:, :2], a, c, lo, hi, d, m[:, 5]]):
        rows.append(",".join(map(str, [int(i), int(j), *vals])))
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
