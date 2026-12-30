"""Recount policies, then check native generation without intervention hooks."""

import csv, json
import numpy as np
import torch
from run import data, fingerprint, GPTNeoXForCausalLM
from evaluate import hit


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    models = [
        GPTNeoXForCausalLM.from_pretrained(
            "/tmp/" + m, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for m in ("14", "31")
    ]
    assert (
        list(map(fingerprint, models))
        == json.load(open("environment.json"))["frozen_before_and_after"]
    )
    for fresh in (False, True):
        arr = np.load("fresh.npz" if fresh else "paths.npz")
        rows = data(fresh)[-1024:]
        assert np.array_equal(arr["y"][-1024:], rows[:, -2:])
        ok = (arr["pred"][-1024:] == arr["y"][-1024:, None]).all(2)
        audit = np.loadtxt(
            "fresh.csv" if fresh else "audit.csv", delimiter=",", skiprows=1, dtype=int
        )
        assert np.array_equal(ok, audit[:, 1:7])
        results = (
            json.load(open("fresh.json"))["results"]
            if fresh
            else {r["method"]: r for r in csv.DictReader(open("results.csv"))}
        )
        for i, name in enumerate(
            ["vote", "pooled"] if fresh else ["output", "internal"]
        ):
            correct = hit(ok, audit[:, 7 + i])
            for k, v in dict(
                correct=correct,
                rescue=correct & ~ok[:, 2],
                harm=~correct & ok[:, 2],
                exclusive=correct & ~ok[:, :3].any(1),
            ).items():
                assert v.sum() == int(results[name][k])
        for path in range(3):
            x = rows[:8, :-2]
            for _ in range(2):
                logits = [m(x, use_cache=False).logits[:, -1] for m in models]
                l = logits[path] if path < 2 else sum(logits) / 2
                x = torch.cat((x, l.argmax(1, keepdim=True)), 1)
            assert np.array_equal(x[:, -2:], arr["pred"][-1024:-1016, path])
    print("Phase 11 audit and generation checks passed")


if __name__ == "__main__":
    main()
