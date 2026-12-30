import numpy as np, json, itertools, sys
from pathlib import Path
from scipy.stats import spearmanr


def summarize(x, pairs):
    scores = x[:, :4].min(1) - x[:, 4]
    return scores, pairs[int(scores.argmax())]


def report():
    env = json.loads(Path("train_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    )
    x = np.loadtxt("train.csv", delimiter=",", skiprows=1).reshape(192, 10, 6)
    assert np.isfinite(x).all()
    legacy = np.loadtxt("legacy.csv", delimiter=",", skiprows=1).reshape(x.shape)
    old = (
        np.loadtxt("../156/train.csv", delimiter=",", skiprows=1)
        .reshape(192, 6, 3)
        .mean(2)
    )
    bank = json.loads(Path("config.yaml").read_text())["bank"]
    pairs = list(itertools.combinations(bank, 2))
    rows = ["first,second,recipient,single1,single2,additive,joint,rms,gain_vs_best"]
    m = x.mean(0)
    gains, choice = summarize(m, pairs)
    for k, (i, j) in enumerate(pairs):
        np.testing.assert_allclose(
            legacy[:, k, :3],
            old[:, [0, 1 + bank.index(i), 1 + bank.index(j)]],
            atol=1e-5,
            rtol=0,
        )
        rows.append(",".join(map(str, [i, j, *m[k], gains[k]])))
    out = dict(
        selected=choice,
        legacy_choice=summarize(legacy.mean(0), pairs)[1],
        max_single_difference=float(np.max(abs(x[:, :, :3] - legacy[:, :, :3]))),
        passes=bool(gains.max() > 0),
        rms_gain_spearman=spearmanr(m[:, 5], gains).statistic,
    )
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
        "choice.json": json.dumps(choice),
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
        print(s)
