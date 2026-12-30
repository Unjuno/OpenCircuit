from pathlib import Path
import numpy as np
import json, sys
from sklearn.metrics import roc_auc_score


def metrics(hit, take):
    y = np.where(take, hit[:, 1], hit[:, 0]).reshape(-1, 4)
    return [
        int(y[:, 0].sum() * 3 + y[:, 1:].sum()),
        int(y[:, 0].sum()),
        int(y[:, 1:].sum()),
    ]


def report():
    s = np.loadtxt("scores.csv", delimiter=",")
    assert s.shape == (1600, 2) and ((s >= 0) & (s <= 1)).all()
    models = json.loads(Path("model.json").read_text())
    out = {}
    rows = ["split,method,lookup,cross,balanced,taken,cross_auc"]
    for split, p in zip(["train", "cal", "val"], np.split(s, [960, 1280])):
        env = json.loads(Path(split + "_environment.json").read_text())
        assert (
            env["updated"] == 0
            and env["frozen"]
            == json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
        )
        data = np.loadtxt("../199/" + split + "_compact.csv", delimiter=",")
        hit = (data[:, :2] == data[:, 3:5]).all(1)[:, None] & (
            data[:, 2, None] == data[:, 5:7]
        )
        crossed = np.arange(len(hit)) % 4 != 0
        if split == "cal":
            for j, k in enumerate(["14M", "70M"]):
                models[k]["threshold"] = max(
                    np.arange(1, 20) / 20,
                    key=lambda t: (
                        metrics(hit, p[:, j] >= t)[0],
                        -(p[:, j] >= t).sum(),
                        t,
                    ),
                )
        if split == "train":
            out["train_auc"] = [roc_auc_score(crossed, f) for f in p.T]
            continue
        masks = {
            "never": np.zeros(len(hit), bool),
            "14M": p[:, 0] >= models["14M"]["threshold"],
            "70M": p[:, 1] >= models["70M"]["threshold"],
            "always": np.ones(len(hit), bool),
            "parser": crossed,
        }
        scores = {}
        for k, take in masks.items():
            score, a, b = metrics(hit, take)
            scores[k] = [score, a]
            auc = roc_auc_score(crossed, p[:, int(k == "70M")]) if k in models else ""
            rows.append(
                ",".join(
                    map(
                        str, [split, k, a, b, score / (len(hit) * 1.5), take.sum(), auc]
                    )
                )
            )
    best = max(["never", "14M", "70M"], key=scores.get)
    out.update(
        selected=best,
        advance=bool(
            scores[best][0] > scores["never"][0]
            and scores[best][1] >= scores["never"][1] - 4
        ),
    )
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
        "lock.json": json.dumps(dict(selected=best, models=models), indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
