import json, numpy as np
from pathlib import Path


def choose():
    a = np.loadtxt("../156/train.csv", delimiter=",", skiprows=1).reshape(192, 6, 3)
    old = np.loadtxt("../150/test.csv", delimiter=",", skiprows=1)[:, :60].reshape(
        192, 10, 6
    )
    np.testing.assert_allclose(a[:, 0], old[:, 2, 3:], atol=1e-7, rtol=0)
    bank = json.loads(Path("../156/config.yaml").read_text())["bank"]
    assert len({h // 4 for h in bank}) == len(bank)
    return sorted(bank, key=lambda h: (a[:, 1 + bank.index(h)].mean(), h))[:2]


if __name__ == "__main__":
    with open("choice.json", "x") as f:
        json.dump(choose(), f)
