import hashlib, json, resource, runpy, sys, time
from pathlib import Path
import torch as t
import numpy as np
from tokenizers import Tokenizer

sys.path[:0] = ["../33", "../39"]
from inputs import generate
from samples import abstract

p = runpy.run_path("../33/run.py")
bounds = runpy.run_path("../40/evaluate.py")["bounds"]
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
    ]:
        assert not new & signatures(k, 768)
    x = generate(seed, 512)[:, 1]
    assert len(abstract(x)) == 512
    y = x.copy()
    tok = Tokenizer.from_file("/tmp/14/tokenizer.json")
    for cols, word in [([1, 6, 11, 16], " ="), ([4, 9, 14], "\n")]:
        (token,) = tok.encode(word).ids
        y[:, :, cols] = token
    assert all(
        tok.encode(tok.decode(r.tolist())).ids == r.tolist() for r in y.reshape(-1, 19)
    )
    return t.tensor(np.concatenate([x, y]).reshape(-1, 19))


def scale_input(x, head, width, scale):
    z = x.clone()
    z[:, -2:, head * width : (head + 1) * width] *= 1 + scale
    return z


def internal(m, x):
    layer, h = divmod(c["head"], c["heads"])
    proj = m.gpt_neox.layers[layer].attention.dense
    hook = proj.register_forward_pre_hook(
        lambda _, a: (scale_input(a[0], h, a[0].shape[-1] // c["heads"], c["scale"]),)
    )
    try:
        return p["forward"](m, x, t.full((len(x),), -1), False)
    finally:
        hook.remove()


def score(a, b, r):
    x = r[:, :18]

    def forward(model, head=-1):
        return p["forward"](model, x, t.full((len(x),), head), False)

    u, v = forward(a), forward(b)
    response = c["scale"] * (u - forward(a, c["head"]))
    zs = [
        u,
        v,
        (u + v) / 2,
        u + response,
        internal(a, x),
        v + response,
        0.25 * u + 0.75 * v,
    ]
    results = []
    for z in zs:
        hit = (z.argmax(-1) == r[:, 17:]).all(1)
        loss = -z.log_softmax(-1).gather(-1, r[:, 17:, None]).reshape(-1, 2).mean(1)
        results.extend([hit.float(), loss])
    values = t.stack(results, 1).numpy()
    feasible = np.full((len(r), 4), np.nan)
    # Interpolation is needed only on transfer hits that lack a fixed alternative.
    for i in range(len(r)):
        if values[i, 10] and not values[i, [0, 2, 4, 6, 8, 12]].any():
            for j in range(2):
                feasible[i, 2 * j : 2 * j + 2] = bounds(
                    u[i, j].numpy(), v[i, j].numpy(), r[i, 17 + j].item(), c["tol"]
                )
    return np.column_stack([values, feasible])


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
    for path in (__file__, "../33/run.py", "../40/evaluate.py"):
        key.update(Path(path).read_bytes())
    cache = Path("/tmp") / key.hexdigest()
    cache.mkdir(exist_ok=True)
    out = []
    for i, r in enumerate(rows.split(c["batch"])):
        f = cache / f"{i}.npy"
        if not f.exists():
            np.save(cache / "tmp.npy", score(*models, r))
            (cache / "tmp.npy").replace(f)
        out.append(np.load(f))
        print(i, flush=True)
    assert list(map(p["fingerprint"], models)) == hashes
    names = ["14m", "31m", "mean", "self", "internal", "transfer", "weighted"]
    cols = [v for k in names for v in [k, "nll_" + k]] + [
        "low1",
        "high1",
        "low2",
        "high2",
    ]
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
