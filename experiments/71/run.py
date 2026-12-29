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
        5601,
        7001,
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
    rows = v.reshape(-1, 19)
    for name in ("31", "70"):
        other = Tokenizer.from_file("/tmp/" + name + "/tokenizer.json")
        assert tok.get_vocab(False) == other.get_vocab(False)
        assert all(
            other.encode(tok.decode(r.tolist()), add_special_tokens=False).ids
            == r.tolist()
            for r in rows
        )
    return t.tensor(rows)


def score(a, b, large, r):
    x = r[:, :18]

    def forward(model, head=-1):
        return p["forward"](model, x, t.full((len(x),), head), False)

    u, v = forward(a), forward(b)
    response = c["scale"] * (u - forward(a, c["head"]))
    w = forward(large)
    zs = [
        u,
        v,
        w,
        (u + v + w) / 3,
        (u + v) / 2,
        u + response,
        v + response,
        w + response,
    ]
    hits = []
    nll = []
    for z in zs:
        hits.append((z.argmax(-1) == r[:, 17:]).all(1).float())
        nll.append(
            -z.log_softmax(-1).gather(-1, r[:, 17:, None]).reshape(-1, 2).mean(1)
        )
    features = []
    for i in [0, 1, 4, 5, 6, 7]:
        top = zs[i][:, 0].log_softmax(1).topk(2).values
        features.extend([top[:, 0], top[:, 0] - top[:, 1]])
    disagree = [
        (zs[i][:, 0].argmax(1) != zs[7][:, 0].argmax(1)).float()
        for i in [0, 1, 4, 5, 6]
    ]
    return t.stack(hits + nll + features + disagree, 1).numpy()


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
        for name in ("14", "31", "70")
    ]
    hashes = json.loads(Path("../11/environment.json").read_text())[
        "frozen_before_and_after"
    ]
    hashes.append(json.loads(Path("../14/environment.json").read_text())["frozen"][0])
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
            if i == 0:
                altered = r.clone()
                altered[:, 17] = 0
                assert np.array_equal(values[:, 16:], score(*models, altered)[:, 16:])
            np.save(cache / "tmp.npy", values)
            (cache / "tmp.npy").replace(f)
        out.append(np.load(f))
        print(i, flush=True)
    assert list(map(p["fingerprint"], models)) == hashes
    names = ["14m", "31m", "70m", "mean3", "mean2", "self", "to31", "to70"]
    cols = names + ["nll_" + k for k in names]
    cols += [
        v for i in [0, 1, 4, 5, 6, 7] for v in ["logp_" + names[i], "gap_" + names[i]]
    ]
    cols += ["disagree_" + names[i] for i in [0, 1, 4, 5, 6]]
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
                parameters=[sum(v.numel() for v in m.parameters()) for m in models],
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
