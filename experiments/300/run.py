from pathlib import Path
import json, sys, numpy as np


def copy_four(prompt):
    pairs = [
        i
        for i in range(len(prompt) - 3)
        if tuple(prompt[i : i + 2]) == tuple(prompt[-2:])
    ]
    if len(pairs) != 1 or pairs[0] + 6 > len(prompt) - 2:
        return None
    return tuple(prompt[pairs[0] + 2 : pairs[0] + 6])


def audit():
    seen = set()
    rows = [
        "panel,n,duplicate_multisets,training_targets,training_cues,training_vocab_overlap,rule_hits,abstain"
    ]
    for n in json.loads(Path("config.yaml").read_text())["panels"]:
        x = np.loadtxt(f"../{n}/tables.csv", delimiter=",", dtype=int)
        targets = list(map(tuple, x[:, 12:]))
        cues = list(map(tuple, x[:, 10:12]))
        vocab = set(x[:, :12].flatten())
        if n == 293:
            train_words, train_targets, train_cues = vocab, set(targets), set(cues)
        before = len(seen)
        seen.update(tuple(sorted(r[:10])) for r in x)
        hits = [copy_four(r[:12]) for r in x]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        n,
                        len(x),
                        len(x) + before - len(seen),
                        sum(y in train_targets for y in targets),
                        sum(y in train_cues for y in cues),
                        len(vocab & train_words),
                        sum(y == p for p, y in zip(hits, targets)),
                        hits.count(None),
                    ],
                )
            )
        )
    return rows
