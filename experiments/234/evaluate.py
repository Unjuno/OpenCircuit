from pathlib import Path
from arms import names
import json, sys
import numpy as np


def ceilings(ok):
    whole = ok.all(2).any(1)
    tokens = ok.any(1).all(1)
    return whole, tokens


def report():
    cfg = json.loads(Path("config.yaml").read_text())
    x = np.loadtxt(cfg["source"], delimiter=",", dtype=int)
    ok = x[:, 3:].reshape(96, len(names), 3) == x[:, None, :3]
    hit = ok.all(2)
    rows = [
        "group,arm,hits,wrong_space,wrong_tens,wrong_units,rescue_vs_instruct,harm_vs_instruct"
    ]
    out = {}
    n = cfg["carry_start"]
    for group, sl in [
        ("all", slice(None)),
        ("plain", slice(n)),
        ("carry", slice(n, None)),
    ]:
        a = hit[sl, 1]
        for i, name in enumerate(names):
            h = hit[sl, i]
            errors = np.bincount(ok[sl, i][~h].argmin(1), minlength=3)
            rows.append(
                ",".join(
                    map(
                        str,
                        [group, name, h.sum(), *errors, (h & ~a).sum(), (~h & a).sum()],
                    )
                )
            )
        entry = {}
        for k, ix in [
            ("baseline", [0, 1, 2]),
            ("real", [0, 1, 2, *range(3, 15, 2)]),
            ("sham", [0, 1, 2, *range(4, 15, 2)]),
        ]:
            w, t = ceilings(ok[sl][:, ix])
            entry[k] = dict(whole=int(w.sum()), token=int(t.sum()))
        entry["reachable"] = int((ok[sl, 1, :2].all(1) & ~a).sum())
        out[group] = entry
    out["next"] = "units" if out["all"]["reachable"] >= 20 else "tens"
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
