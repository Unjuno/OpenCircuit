import numpy as np, json
from pathlib import Path


def offsets(raw):
    means = raw.reshape(-1, 4, 4).mean((0, 2))
    return means - means[0]


if __name__ == "__main__":
    scores = np.loadtxt("adapt.csv", delimiter=",", skiprows=1)
    assert scores.shape == (1024,)
    Path("offsets.json").write_text(json.dumps(offsets(scores).tolist()))
