import runpy, json, numpy as np
from pathlib import Path


def lock():
    train = np.loadtxt("../150/test.csv", delimiter=",", skiprows=1)[:, :60].reshape(
        192, 10, 6
    )[:, :3, 3:]
    banks = []
    for phase in (156, 164):
        a = np.loadtxt(f"../{phase}/train.csv", delimiter=",", skiprows=1).reshape(
            192, 6, 3
        )
        np.testing.assert_allclose(a[:, 0], train[:, 2], atol=1e-7, rtol=0)
        banks.append(a[:, 1:])
    x = np.concatenate([train, *banks], axis=1).transpose(0, 2, 1)
    fit = runpy.run_path("../154/fit.py")["fit"]
    return [fit(x), fit(x[:, :, [0, 1] + [2] * 11])]


if __name__ == "__main__":
    with open("choice.json", "x") as f:
        json.dump(lock(), f, indent=2)
