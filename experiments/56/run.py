import hashlib, json, resource, runpy, sys, time
from pathlib import Path
import torch as t
import numpy as np
from tokenizers import Tokenizer

sys.path[:0] = ["../33", "../39"]
from inputs import generate
from samples import abstract

p = runpy.run_path("../33/run.py")

c = p["C"]


def tables():
    def signatures(k, n):
        rng = np.random.default_rng(k)
        return {
            tuple(sorted(zip(*(rng.choice(16, 3, replace=False) for _ in range(3)))))
            for _ in range(n)
        }

    seed = c["seed"]
    new = signatures(seed, 512)
    assert len(new) == 512
    for k in [
        *range(20, 39),
        3901,
        3902,
        4101,
        4102,
        4201,
        4202,
        4301,
        4401,
        4701,
        4801,
        4901,
        5101,
        5201,
        5501,
    ]:
        assert not new & signatures(k, 768)
    x = generate(seed, 512)[:, 1]
    assert len(abstract(x)) == 512
    tok = Tokenizer.from_file("/tmp/14/tokenizer.json")
    variants = []
    for sep, end in [(":", ","), (" =", "\n"), (":", "\n"), (" =", ",")]:
        y = x[:448].copy()
        for cols, word in [([1, 6, 11, 16], sep), ([4, 9, 14], end)]:
            (token,) = tok.encode(word).ids
            y[:, :, cols] = token
        assert all(
            tok.encode(tok.decode(r.tolist())).ids == r.tolist()
            for r in y.reshape(-1, 19)
        )
        variants.append(y)
    v = np.stack(variants, axis=1)
    assert (v[:, :, :, 17:] == v[:, :1, :, 17:]).all()
    return t.tensor(
        np.concatenate([v[:192, :2].reshape(-1, 19), v[192:].reshape(-1, 19)])
    )


def score(a, b, r):
    x = r[:, :18]

    def forward(model, head=-1):
        return p["forward"](model, x, t.full((len(x),), head), False)

    u, v = forward(a), forward(b)
    response = c["scale"] * (u - forward(a, c["head"]))
    zs = [u, v, (u + v) / 2, u + response, v + response]
    hits = []
    features = []
    for z in zs:
        hits.append((z.argmax(-1) == r[:, 17:]).all(1).float())
        top = z[:, 0].log_softmax(-1).topk(2).values
        features.extend([top[:, 0], top[:, 0] - top[:, 1]])
    return t.stack(hits + features, 1).numpy()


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
                other[:, 17] = 0
                assert np.array_equal(values[:, 5:], score(*models, other)[:, 5:])
            np.save(cache / "tmp.npy", values)
            (cache / "tmp.npy").replace(f)
        out.append(np.load(f))
        print(i, flush=True)
    assert list(map(p["fingerprint"], models)) == hashes
    names = ["14m", "31m", "mean", "self", "transfer"]
    cols = names + [v for k in names for v in ["logp_" + k, "gap_" + k]]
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
