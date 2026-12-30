from pathlib import Path
import json, runpy, numpy as np


def read(split):
    train = split == "train"
    env = json.loads(Path(split + "_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    )
    a = np.loadtxt(split + ".csv", delimiter=",", skiprows=1).reshape(
        192, 1 if train else 2, 6, 3
    )
    if train:
        base = np.loadtxt("../150/test.csv", delimiter=",", skiprows=1)[:, :60].reshape(
            192, 1, 10, 6
        )[:, :, :, 3:]
    else:
        base = (
            np.loadtxt("../155/test.csv", delimiter=",", skiprows=1)
            .reshape(192, 2, 74)[:, :, :72]
            .reshape(192, 2, 12, 6)[:, :, :, 3:]
        )
    assert (a >= 0).all() and np.isfinite(a).all()
    np.testing.assert_allclose(base[:, :, 2], a[:, :, 0], atol=1e-7, rtol=0)
    return np.concatenate([base[:, :, :3], a[:, :, 1:]], axis=2).transpose(
        0, 1, 3, 2
    ), base


def lock():
    x, _ = read("train")
    return runpy.run_path("../154/fit.py")["fit"](x)


if __name__ == "__main__":
    with open("choice.json", "x") as f:
        json.dump(lock(), f, indent=2)
