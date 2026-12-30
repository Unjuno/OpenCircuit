import sys, time, json, csv, resource
from pathlib import Path
import torch
import numpy as np

sys.path.insert(0, "../40")
from evaluate import bounds

sys.path[:0] = ["../33", "../23"]
from inputs import generate
from transformers import GPTNeoXForCausalLM
import hashlib


def digest(m):
    h = hashlib.sha256()
    for v in m.state_dict().values():
        h.update(v.numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def main(transform=lambda x: x):
    start = time.monotonic()
    torch.set_num_threads(4)
    c = json.load(open("config.yaml"))
    hits = np.loadtxt("audit.csv", skiprows=641, delimiter=",", dtype=int).astype(bool)
    q = np.genfromtxt("choices.csv", names=True, delimiter=",", dtype=int)["full"]
    solved = hits[np.arange(len(q)), q].reshape(-1, 2).all(1)
    idx = np.flatnonzero(
        solved & ~hits[:, [0, 1, 2, 3, 5]].any(1).reshape(-1, 2).all(1)
    )
    if not len(idx):
        Path("bounds.csv").write_text("table,query,control,low1,high1,low2,high2\n")
        Path("oracle_environment.json").write_text('{"queries":0}')
        return
    x = torch.tensor(
        transform(np.concatenate([generate(seed, 512)[:, 1] for seed in c["seeds"]]))[
            idx
        ].reshape(-1, 19)
    )
    models = [
        GPTNeoXForCausalLM.from_pretrained(
            "/tmp/" + k, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for k in ("14", "31")
    ]
    hashes = json.load(open("environment.json"))["frozen"]
    assert list(map(digest, models)) == hashes
    u, v = [
        m.embed_out(
            m.gpt_neox(x[:, :18], use_cache=False).last_hidden_state[:, -2:]
        ).numpy()
        for m in models
    ]
    assert list(map(digest, models)) == hashes
    rows = (idx[:, None] * 2 + np.arange(2)).flatten()
    for k, z in enumerate([u, v, (u + v) / 2, 0.25 * u + 0.75 * v]):
        assert np.array_equal((z.argmax(-1) == x.numpy()[:, 17:]).all(1), hits[rows, k])
    with open("bounds.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["table", "query", "control", "low1", "high1", "low2", "high2"])
        for i, r in enumerate(rows):
            w.writerow(
                [
                    r // 2,
                    r % 2,
                    int(hits[r, 5]),
                    *[
                        val
                        for j in range(2)
                        for val in bounds(
                            u[i, j], v[i, j], x[i, 17 + j].item(), c["tolerance"]
                        )
                    ],
                ]
            )
    Path("oracle_environment.json").write_text(
        json.dumps(
            dict(
                frozen=hashes,
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(0).ru_maxrss,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
