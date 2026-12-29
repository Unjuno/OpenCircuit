"""Run from phase 11. Regenerate one phase 10 bank in a temporary directory."""

import os, sys, tempfile, json, csv
from pathlib import Path

source = Path("../10").resolve()
sys.path.insert(0, str(source))
import evaluate as e

with tempfile.TemporaryDirectory() as tmp:
    os.chdir(tmp)
    e.run.bank(("sum", 1201, "test"))
    d = e.read("sum", "test")[0]
    cfg = json.loads((source / "sum_thresholds.json").read_text())["local_both"]["net"]
    result = e.eval_policy(d, d["local"][2], cfg, "sum", "local_both", "net", 1201)
    print(cfg, result)
    with (source / "sum_policies.csv").open() as f:
        row = next(
            r
            for r in csv.DictReader(f)
            if (r["mode"], r["policy"], r["seed"]) == ("local_both", "net", "1201")
        )
    assert all(str(v) == row[k] for k, v in result.items())
