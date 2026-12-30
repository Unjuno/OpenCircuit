from pathlib import Path
import json, runpy, numpy as np


def read(s):
    env = json.loads(Path(s + "_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"]
    )
    k = {"150": 10, "165": 17, "167": 19}[s]
    old = np.loadtxt(f"../{s}/test.csv", delimiter=",", skiprows=1)[:, : k * 6].reshape(
        -1, k, 6
    )[:, :, 3:]
    a = np.loadtxt(s + ".csv", delimiter=",", skiprows=1).reshape(len(old), 13, 3)
    assert np.isfinite(a).all() and (a >= 0).all()
    np.testing.assert_allclose(a[:, [2, 6, 10]], old[:, :3], atol=1e-7, rtol=0)
    return a.transpose(0, 2, 1), old.transpose(0, 2, 1)


def lock():
    return runpy.run_path("../154/fit.py")["fit"](read("150")[0])


if __name__ == "__main__":
    weights = lock()
    with open("choice.json", "x") as f:
        json.dump(weights, f, indent=2)
