from pathlib import Path
import numpy as np, json, unicodedata

cfg = json.loads(Path("config.yaml").read_text())
data = [r.split("\t") for r in Path("countries.tsv").read_text().splitlines()]


def panel():
    return [
        data[i]
        for i in np.random.default_rng(cfg["seed"]).permutation(
            np.arange(3, len(data))
        )[cfg["screen"] :]
    ]


def prompt(a):
    return cfg["prefix"] + a + ","


def parse(s):
    s = unicodedata.normalize("NFD", s.split("\n")[0].casefold())
    return tuple(
        w.strip()
        for w in "".join(c for c in s if not unicodedata.combining(c)).split(",")
    )
