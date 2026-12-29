import numpy as np
import csv, io, json, sys
from pathlib import Path
from sklearn.metrics import average_precision_score
from policy import events


def main():
    y = np.loadtxt("audit.csv", delimiter=",", skiprows=641, dtype=int).astype(bool)
    a = np.loadtxt("choices.csv", delimiter=",", skiprows=1)
    assert y.shape == (2048, 6) and a.shape == (2048, 4)
    assert np.isin(a[:, :2], [0, 1, 2, 4]).all()
    assert ((a[:, 2:] >= 0) & (a[:, 2:] <= 1)).all()
    paths = {name: np.full(2048, i) for i, name in enumerate(["14m", "31m", "mean"])}
    paths.update(old=a[:, 0].astype(int), new=a[:, 1].astype(int))
    pairs = {
        k: y[np.arange(len(y)), d].reshape(2, 512, 2).all(2) for k, d in paths.items()
    }
    draws = np.random.default_rng(4801).integers(512, size=(20000, 512), dtype=np.int16)
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "format policy paired rescues harms exclusive interventions transfer".split()
    )
    info = {}
    for i, fmt in enumerate(["colon", "equals"]):
        sl = slice(i * 1024, (i + 1) * 1024)
        base = pairs["14m"][i]
        for k, d in paths.items():
            hit = pairs[k][i]
            w.writerow(
                [
                    fmt,
                    k,
                    hit.sum(),
                    (hit & ~base).sum(),
                    (~hit & base).sum(),
                    (hit & ~(base | pairs["31m"][i] | pairs["mean"][i])).sum(),
                    (d[sl] != 0).sum(),
                    (d[sl] == 4).sum(),
                ]
            )
        info[fmt] = {}
        for j, key in enumerate(["rescue", "harm"]):
            target = events(y[sl])[:, 2, j]
            score = a[sl, 2 + j]
            info[fmt][key] = dict(
                prevalence=target.mean(),
                brier=((score - target) ** 2).mean(),
                ap=float(average_precision_score(target, score))
                if target.any()
                else None,
            )
    ci = {}
    shifts = {}
    for k, b in pairs.items():
        delta = b[1].astype(int) - b[0]
        shifts[k] = dict(gained=int((delta > 0).sum()), lost=int((delta < 0).sum()))
        if k != "new":
            d = pairs["new"][1].astype(int) - b[1]
            ci[k] = np.quantile(d[draws].mean(1), [0.025 / 4, 1 - 0.025 / 4]).tolist()
    info.update(
        intervals=ci,
        shifts=shifts,
        passed=bool(
            min(v[0] for v in ci.values()) > 0
            and pairs["new"][0].sum() >= pairs["old"][0].sum()
        ),
    )
    if "--save" in sys.argv:
        Path("summary.json").write_text(json.dumps(info, indent=2))
        Path("results.csv").write_text(f.getvalue())
    assert json.loads(Path("summary.json").read_text()) == info
    assert Path("results.csv").read_text() == f.getvalue()
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../11/environment.json").read_text())[
            "frozen_before_and_after"
        ]
    )
    print(info["passed"])


if __name__ == "__main__":
    main()
