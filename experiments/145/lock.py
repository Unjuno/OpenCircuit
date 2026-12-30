from router import np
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
