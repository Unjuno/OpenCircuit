import sys, json
from pathlib import Path

sys.path.insert(0, "../212")
from dates import tables


def pairs(split):
    groups = tables(json.loads(Path("config.yaml").read_text()))[split]
    return [
        (q.replace("=>", "maps to").replace("/", "."), y.replace("/", "."))
        for g in groups
        for q, y in g
    ]
