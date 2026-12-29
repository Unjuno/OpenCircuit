import json, runpy, time
from pathlib import Path
import numpy as np


def classify(values, y):
    matches = values == y[:, None, :]
    full = matches.all(2)
    first = matches[:, :, 0]
    return np.column_stack(
        [
            np.where(full.any(1), full.argmax(1), -1),
            np.where(first.any(1), first.argmax(1), -1),
            matches.any(1).all(1),
        ]
    )


def main():
    start = time.monotonic()
    assert json.loads(Path("config.yaml").read_text()) == json.loads(
        Path("../73/config.yaml").read_text()
    )
    rows = runpy.run_path("../73/run.py")["tables"]().numpy()
    values = np.stack([rows[:, i : i + 3] for i in (2, 8, 14)], 1)
    y = np.loadtxt("../73/audit.csv", delimiter=",", skiprows=1, dtype=int)[:, 9:]
    np.savetxt(
        "attribution.csv",
        classify(values, y),
        fmt="%d",
        delimiter=",",
        header="full_row,first_row,role_valid",
        comments="",
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(seconds=time.monotonic() - start, numpy=np.__version__), indent=2
        )
    )


if __name__ == "__main__":
    main()
