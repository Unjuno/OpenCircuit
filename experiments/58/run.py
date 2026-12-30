import hashlib, json, resource, runpy, sys, time
from pathlib import Path
import torch as t
import numpy as np
from tokenizers import Tokenizer

sys.path[:0] = ["../33", "../39"]


p = runpy.run_path("../33/run.py")

c = p["C"]


def tables():
    tok = Tokenizer.from_file("/tmp/14/tokenizer.json")
    checks = {
        file: digest
        for digest, file in (
            line.split() for line in Path("inputs.sha256").read_text().splitlines()
        )
    }
    seen = set()
    rows = []
    for book in c["books"]:
        path = Path(f"/tmp/{book}.txt")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checks[str(path)]
        text = " ".join(path.read_text().splitlines()[500:])
        ids = tok.encode(" ".join(text.split())).ids
        n = 0
        for i in range(0, len(ids) - 17, 18):
            key = tuple(ids[i : i + 16])
            if key in seen:
                continue
            seen.add(key)
            rows.append(ids[i : i + 18])
            n += 1
            if n == 512:
                break
        assert n == 512
    return t.tensor(rows)


def score(a, b, r):
    x = r[:, :17]

    def forward(model, head=-1):
        return p["forward"](model, x, t.full((len(x),), head), False)

    u, v = forward(a), forward(b)
    response = c["scale"] * (u - forward(a, c["head"]))
    zs = [u, v, (u + v) / 2, u + response, v + response]
    hits = []
    losses = []
    features = []
    for z in zs:
        hits.append((z.argmax(-1) == r[:, 16:]).all(1).float())
        losses.append(
            -z.log_softmax(-1).gather(-1, r[:, 16:, None]).reshape(-1, 2).mean(1)
        )
        top = z[:, 0].log_softmax(-1).topk(2).values
        features.extend([top[:, 0], top[:, 0] - top[:, 1]])
    return t.stack(hits + features + losses, 1).numpy()


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(4)
    rows = tables()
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
        rows.numpy().tobytes() + str((c, hashes, t.__version__)).encode()
    )
    for path in (__file__, "../33/run.py"):
        key.update(Path(path).read_bytes())
    cache = Path("/tmp") / key.hexdigest()
    cache.mkdir(exist_ok=True)
    out = []
    for i, r in enumerate(rows.split(c["batch"])):
        f = cache / f"{i}.npy"
        if not f.exists():
            values = score(*models, r)
            if not i:
                other = r.clone()
                other[:, 16] = 0
                assert np.array_equal(values[:, 5:15], score(*models, other)[:, 5:15])
            np.save(cache / "tmp.npy", values)
            (cache / "tmp.npy").replace(f)
        out.append(np.load(f))
        print(i, flush=True)
    assert list(map(p["fingerprint"], models)) == hashes
    names = ["14m", "31m", "mean", "self", "transfer"]
    cols = names + [v for k in names for v in ["logp_" + k, "gap_" + k]]
    cols += ["nll_" + k for k in names]
    np.savetxt(
        "audit.csv",
        np.concatenate(out),
        delimiter=",",
        header=",".join(cols),
        comments="",
        fmt="%.17g",
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(
                frozen=hashes,
                torch=t.__version__,
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(0).ru_maxrss,
                cache=str(cache),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
