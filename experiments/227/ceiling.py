"""Post hoc ceiling for actions affecting only the final token."""

from pathlib import Path
import sys, json
import numpy as np


def report():
    out = {}
    for n, j in [(225, 15), (227, 13)]:
        x = np.loadtxt(f"../{n}/timing.csv", delimiter=",", dtype=int)
        eligible = (x[:, :5] == x[:, 6:11]).all(1)
        correct = eligible & (x[:, 5] == x[:, 11])
        w = np.where(np.arange(len(x)) % 4 == 0, 3, 1)
        out[n] = dict(
            rows=len(x),
            changed=int((x[:, 11] != x[:, j]).sum()),
            eligible=int(eligible.sum()),
            correct=int(correct.sum()),
            recoverable=int((eligible & ~correct).sum()),
            balanced_ceiling=float(w @ eligible / w.sum()),
            balanced_room=float(w @ (eligible & ~correct) / w.sum()),
        )
    return json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    p = Path("ceiling.json")
    if "--save" in sys.argv:
        p.write_text(report())
    else:
        assert p.read_text() == report()
