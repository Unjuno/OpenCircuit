from pathlib import Path
import numpy as np, json

cfg = json.loads(Path("config.yaml").read_text())
verbs = [line.split() for line in Path("verbs.txt").read_text().splitlines()]


def panel():
    return [
        verbs[i]
        for i in np.random.default_rng(cfg["seed"]).permutation(len(verbs))[
            : cfg["screen"]
        ]
    ]


def prompt(word):
    return cfg["prefix"] + word + ","


def parse(s):
    return s.split("\n")[0].strip()
