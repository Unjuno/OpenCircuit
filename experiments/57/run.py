from pathlib import Path
import numpy as np
import time, json


def choices(features):
    x = features.reshape(-1, 5, 2)
    return np.column_stack(
        [x[:, start:, j].argmax(1) + start for start in (0, 3) for j in (0, 1)]
    )


def main():
    start = time.monotonic()
    features = np.loadtxt(
        "../56/audit.csv", delimiter=",", skiprows=769, usecols=range(5, 15)
    )
    assert features.shape == (2048, 10)
    np.savetxt(
        "choices.csv",
        choices(features),
        delimiter=",",
        header="top5,gap5,top2,gap2",
        fmt="%d",
        comments="",
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(seconds=time.monotonic() - start, numpy=np.__version__), indent=2
        )
    )


if __name__ == "__main__":
    main()
