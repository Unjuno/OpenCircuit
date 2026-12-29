import json, time
from pathlib import Path
import numpy as np


def select(p, k):
    rank = np.argsort(-abs(p), axis=1, kind="stable").argsort(1)
    return rank < k


def main():
    start = time.monotonic()
    c = json.loads(Path("config.yaml").read_text())
    p = np.loadtxt("../65/audit.csv", delimiter=",", skiprows=1, usecols=6)
    q = select(p.reshape(-1, c["batch"]), c["budget"])
    np.savetxt("choices.csv", q.ravel(), fmt="%d", header="inspect", comments="")
    Path("environment.json").write_text(
        json.dumps(
            dict(seconds=time.monotonic() - start, numpy=np.__version__), indent=2
        )
    )


if __name__ == "__main__":
    main()
