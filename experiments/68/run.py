from pathlib import Path
import json, time, runpy
import numpy as np

start = time.monotonic()
s = np.loadtxt("../67/audit.csv", delimiter=",", skiprows=1, usecols=8)
q = runpy.run_path("../66/run.py")["select"](s.reshape(-1, 16), 4)
np.savetxt("choices.csv", q.flatten(), header="high", comments="", fmt="%d")
Path("environment.json").write_text(
    json.dumps(dict(numpy=np.__version__, seconds=time.monotonic() - start), indent=2)
)
