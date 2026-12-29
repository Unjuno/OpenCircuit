from pathlib import Path
import json, runpy, time
import numpy as np

start = time.monotonic()
cfg = json.loads(Path("config.yaml").read_text())
prior = runpy.run_path("../38/evaluate.py")
h = np.loadtxt("../37/audit.csv", skiprows=1, max_rows=640, dtype=int, delimiter=",")
x = [np.load(f"../{k}/features.npz")["x"][:, :10] for k in cfg["books"]]
assert all(np.array_equal(z[:640], x[0][:640]) for z in x)
runs, it = prior["train"](np.vstack([x[0][:640]] + [z[640:] for z in x]), h, 10)
p = runs.mean(0)[128:]
d = prior["gate"].choose(p, 4, 0.1)
assert np.array_equal(
    d,
    np.concatenate(
        [
            np.genfromtxt(f"../{k}/choices.csv", delimiter=",", names=True, dtype=int)[
                "full"
            ]
            for k in cfg["books"]
        ]
    ),
)
np.savetxt(
    "scores.csv",
    p[:, [0, 4]],
    header="p14,p_transfer",
    comments="",
    delimiter=",",
    fmt="%.17g",
)
Path("environment.json").write_text(
    json.dumps(
        dict(seconds=time.monotonic() - start, iterations=it, numpy=np.__version__),
        indent=2,
    )
)
