import hashlib, json, resource, runpy, sys, time
from pathlib import Path
import numpy as np
import torch as t

sys.path.insert(0, "../82")
src = runpy.run_path("../82/run.py")
paths = runpy.run_path("../77/run.py")["paths"]
p = src["p"]


def score(a, b, prompt):
    vals = src["candidates"](prompt)
    scores = []
    for val in vals.unbind(1):
        out = paths(a, b, t.cat([prompt, val[:, :2]], 1), 3)
        scores.append(
            t.stack(
                [
                    out[i]
                    .log_softmax(-1)
                    .gather(-1, val.unsqueeze(-1))
                    .sum(1)
                    .squeeze(1)
                    for i in (3, 0, 1, 2)
                ],
                1,
            )
        )
    return t.stack(scores, -1)


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(1)

    def sig(seed):
        rng = np.random.default_rng(seed)
        return {
            tuple(sorted(zip(*(rng.choice(16, 3, replace=False) for _ in range(3)))))
            for _ in range(768)
        }

    cfg = src["c"]
    new = sig(cfg["seed"])
    for seed in (8201, 8401, 8501, 8601):
        assert not new & sig(seed)
    rows = src["tables"]()
    assert rows.shape == (2048, 23)
    models = [
        p["GPTNeoXForCausalLM"]
        .from_pretrained(
            "/tmp/" + name, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for name in ("14", "31")
    ]
    hashes = json.loads(Path("../11/environment.json").read_text())[
        "frozen_before_and_after"
    ]
    assert list(map(p["fingerprint"], models)) == hashes
    key = hashlib.sha256(
        rows.numpy().tobytes() + str((cfg, hashes, t.__version__)).encode()
    )
    for file in (
        __file__,
        "../82/run.py",
        "../77/run.py",
        "../82/ranking.py",
        "../33/run.py",
    ):
        key.update(Path(file).read_bytes())
    cache = Path("/tmp") / key.hexdigest()
    cache.mkdir(exist_ok=True)
    out = []
    for i, r in enumerate(rows.split(cfg["batch"])):
        f = cache / f"{i}.npy"
        if not f.exists():
            scores = score(*models, r[:, :20])
            ref = (src["candidates"](r[:, :20]) == r[:, None, 20:]).all(2)
            assert (ref.sum(1) == 1).all()
            np.save(
                cache / "tmp.npy",
                t.column_stack([scores.flatten(1), ref.long().argmax(1)]).numpy(),
            )
            (cache / "tmp.npy").replace(f)
        out.append(np.load(f))
        print(i, flush=True)
    assert list(map(p["fingerprint"], models)) == hashes
    cols = [k + str(j) for k in ("self", "14m", "31m", "mean") for j in range(3)] + [
        "reference"
    ]
    np.savetxt(
        "audit.csv",
        np.concatenate(out),
        delimiter=",",
        fmt="%.10g",
        header=",".join(cols),
        comments="",
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(
                cache=str(cache),
                seconds=time.monotonic() - start,
                torch=t.__version__,
                peak_kib=resource.getrusage(0).ru_maxrss,
                frozen=hashes,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
