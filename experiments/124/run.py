import numpy as np
import runpy, json, time
from pathlib import Path

assess = runpy.run_path("../123/evaluate.py")["assess"]


def rank(x):
    return x[:, 0] - x[:, 1:].max(1)


def report():
    x = np.loadtxt("../123/audit.csv", delimiter=",", skiprows=1)
    assert not (rank(x.reshape(36, 5, 5)) == 0).any()
    return assess(x, rank)


if __name__ == "__main__":
    start = time.perf_counter()
    for f, s in report().items():
        Path(f).write_text(s)
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.perf_counter() - start,
                numpy=np.__version__,
                updates=0,
                model_calls=0,
            )
        )
    )
