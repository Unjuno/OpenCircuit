import runpy, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "../256")
r = runpy.run_path("../256/run.py")
old = r["read"]("../245/").reshape(96, 4, 9)
arms = list(old.transpose(1, 0, 2))
for n in [255, 254]:
    a = r["read"](f"../{n}/screen_")
    arms.append(np.column_stack([a[:, 9], a[:, 34:42]]))
gold, *p = r["decoded"]("../256/SmolLM2-135M-Instruct", arms, False)
cfg = Path("config.yaml")
# Reconstruct training inputs independently of current config.
from lists import np, json
import itertools

c = json.loads(Path("../256/config.yaml").read_text())
rng = np.random.default_rng(c["seed"])
bank = [a for a in itertools.combinations(range(10), 3) if list(a) != sorted(c["demo"])]
rows = [
    rng.permutation(bank[i]).tolist() for i in rng.choice(len(bank), 48, replace=False)
]
f = r["features"](np.array(p).T.tolist(), rows * 2)
w = r["fit"](f, np.array(p).T == gold[:, None])
if "--save" in sys.argv:
    np.savetxt("weights.csv", w, delimiter=",")
np.testing.assert_allclose(w, np.loadtxt("weights.csv"), atol=1e-10)
