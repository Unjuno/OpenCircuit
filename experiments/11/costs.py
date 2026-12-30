"""Approximate dense matmul FLOPs. No attention scores, activation or memory costs."""

import json
from pathlib import Path
import numpy as np


def trunk(length):
    return 2 * 12 * 6 * (128**2 + 256**2) * length


def budget(file):
    d = np.load(file)
    parts = {}
    for name, sl in (
        [("fresh", slice(None))]
        if file == "fresh.npz"
        else [("cal", slice(32)), ("val", slice(32, 48)), ("test", slice(48, None))]
    ):
        n = len(d["prefixes"][sl]) * 32
        m = int(d["prefixes"][sl].sum())
        head = 2 * (128 + 4 * 256) * 50304 + 4 * 128 * 256
        parts[name] = dict(
            rows=n,
            decode_prefixes=m,
            prefill=n * (trunk(16) + head),
            decode=m * (trunk(17) + head),
            seconds=float(d["seconds"][sl].sum()),
        )
    return parts


if __name__ == "__main__":
    results = json.loads(Path("summary.json").read_text())["gates"]
    fresh = json.loads(Path("fresh.json").read_text())
    cost = dict(
        per_run_feature_fit=1024 * trunk(16),
        per_run_ridge_approx=2
        * (2 * 1024 * 128 * (128 + 256) + 2 * 128**3 / 3 + 2 * 128**2 * 256),
        paths=budget("paths.npz") | budget("fresh.npz"),
        logistic_gradient_estimates={
            k: 4 * 1024 * v["iterations"] * (7 if k == "output" else 785)
            for k, v in results.items()
        },
        pooled_gradient_estimate=4 * 4096 * 24 * fresh["iterations"],
    )
    Path("costs.json").write_text(json.dumps(cost, indent=2))
