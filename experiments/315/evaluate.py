from contextlib import chdir
from run import repeat
from pathlib import Path
import json, numpy as np, sys, os, runpy

cfg = json.loads(Path("config.yaml").read_text())
with chdir("../" + str(cfg["source"])):
    sys.path.insert(0, os.getcwd())
    d = (
        runpy.run_path("evaluate.py", run_name="archive")
        if "--save" not in sys.argv
        else None
    )
    if d is None:
        sys.argv.remove("--save")
        d = runpy.run_path("evaluate.py")
        sys.argv.append("--save")
pred, t = d["pred"], d["target"]
a, b, c = pred[:, :3].T
rep = np.vectorize(repeat)
switch = rep(b) & ~rep(a)
rows = ["arm,exact,correct_repeats,wrong_repeats,eligible_errors,eligible_repeats"]
for name, x in zip(
    ["base", "instruct", "mean", "veto"], [a, b, c, np.where(switch, a, b)]
):
    ok = x == t
    z = rep(x)
    eligible = (
        ~ok
        & ~rep(t)
        & np.array([u.split(",")[0] == v.split(",")[0] for u, v in zip(x, t)])
    )
    rows.append(
        ",".join(
            map(
                str,
                [
                    name,
                    ok.sum(),
                    (ok & z).sum(),
                    (~ok & z).sum(),
                    eligible.sum(),
                    (eligible & z).sum(),
                ],
            )
        )
    )
    if name == "instruct":
        share = float((eligible & z).sum() / max(1, eligible.sum()))
stats = dict(
    share=share,
    concentrated=share >= cfg["threshold"],
    switch=int(switch.sum()),
    advance=bool(ok.sum() > max((a == t).sum(), (c == t).sum())),
)
for f, v in {
    "results.csv": "\n".join(rows) + "\n",
    "summary.json": json.dumps(stats, indent=2),
}.items():
    if "--save" in sys.argv:
        Path(f).write_text(v)
    assert Path(f).read_text() == v
print(*rows, stats, sep="\n")
