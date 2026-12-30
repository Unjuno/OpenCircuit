from router import np, select
from pathlib import Path
import json


def load(path):
    p = Path(path)
    env = json.loads(p.with_name(p.stem + "_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][:2]
    )
    x = np.loadtxt(p, delimiter=",", skiprows=1).reshape(-1, 5, 8)
    assert (
        np.isfinite(x).all() and (np.diff(np.sort(x, axis=1)[:, -2:], axis=1) > 0).all()
    )
    return x


def lock():
    a, b, v = map(load, ["../134/dev.csv", "../134/test.csv", "dev.csv"])
    assert list(map(len, [a, b, v])) == [36, 36, 48]
    return [select(a, b, v, p) for p in [[3, 4, 5, 6, 7], [0, 2]]]


if __name__ == "__main__":
    m = lock()
    with open("choice.json", "x") as f:
        json.dump(m, f, indent=2)
    print([q["threshold"] for q in m])
