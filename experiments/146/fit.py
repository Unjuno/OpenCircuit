import sys, json
from pathlib import Path

sys.path.insert(0, "../145")
from lock import load, np


def fit(x):
    ts = np.array(json.loads(Path("config.yaml").read_text())["temperatures"])
    a = x[None, :, :, :] / ts[:, None, None, None]
    nll = (np.logaddexp.reduce(a, axis=2) - a[:, :, 0]).mean(1)
    return ts[nll.argmin(0)].tolist()


if __name__ == "__main__":
    with open("choice.json", "x") as f:
        json.dump(fit(load("../136/dev.csv")), f)
