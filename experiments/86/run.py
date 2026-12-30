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
        7301,
        7401,
        7601,
        7701,
        7901,
        8101,
        8201,
        8401,
        8501,
        7101,
    ]:
        assert not new & signatures(k, 768)
    x = generate(seed, 512)[:, 1]
    assert len(abstract(x)) == 512
    tok = Tokenizer.from_file("/tmp/14/tokenizer.json")
    variants = []
    for sep, end in [(":", ","), (" =", "\n"), (":", "\n"), (" =", ",")]:
        y = x[:128].copy()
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
    rng = np.random.default_rng(c["modifiers"])
    ids = np.array([tok.encode(" " + w).ids for w in c["words"].split()])
    assert ids.shape == (16, 1)
    modifiers = np.stack([rng.choice(ids[:, 0], 3, replace=False) for _ in range(128)])

    def mod(j):
        return np.broadcast_to(modifiers[:, None, None, j, None], (128, 4, 2, 1))

    target = np.broadcast_to(modifiers[:, None, [0, 2], None], (128, 4, 2, 1))
    rows = np.concatenate(
        [
            v[..., :2],
            mod(0),
            v[..., 2:7],
            mod(1),
            v[..., 7:12],
            mod(2),
            v[..., 12:17],
            target,
            v[..., 17:],
        ],
        axis=-1,
    )
    assert rows.shape == (128, 4, 2, 23)
    assert np.array_equal(rows[:, :, 0, 20:], rows[:, :, 0, 2:5])
    assert np.array_equal(rows[:, :, 1, 20:], rows[:, :, 1, 14:17])
    assert all(
        tok.encode(tok.decode(r.tolist())).ids == r.tolist()
        for r in rows.reshape(-1, 23)
    )
    rows = rows[:, :2]
    moved = rows.copy()
    for pos in (2, 8, 14, 20):
        moved[..., pos : pos + 3] = np.roll(rows[..., pos : pos + 3], -1, axis=-1)
    assert np.array_equal(moved[:, :, 0, 20:], moved[:, :, 0, 2:5])
    assert np.array_equal(moved[:, :, 1, 20:], moved[:, :, 1, 14:17])
    assert all(
        tok.encode(tok.decode(r.tolist())).ids == r.tolist()
        for r in moved.reshape(-1, 23)
    )
    return t.tensor(np.stack([rows, moved], axis=1).reshape(-1, 23))


def paths(a, b, x, n):
    def logits(m):
        return m.embed_out(m.gpt_neox(x, use_cache=False).last_hidden_state[:, -n:])

    u, v = logits(a), logits(b)

    def mask(module, args):
        z = args[0].clone()
        z[:, -n:, 32:64] = 0
        return (z,)

    hook = a.gpt_neox.layers[3].attention.dense.register_forward_pre_hook(mask)
    try:
        delta = c["scale"] * (u - logits(a))
    finally:
        hook.remove()
    return [u, v, (u + v) / 2, u + delta, v + delta]


from ranking import candidates, rank, greedy


def decide(a, b, prompt, m):
    values = candidates(prompt)
    scores = []
    hits = []
    assert (values[:, :, 0].sort(1).values.diff(dim=1) > 0).all()
    for i in range(3):
        val = values[:, i]
        x = t.cat([prompt, val[:, :2]], 1)
        outputs = paths(a, b, x, 3)
        hits.append(t.stack([(z.argmax(-1) == val).all(1) for z in outputs], 1))
        lp = [l.log_softmax(-1) for l in outputs]
        if i == 0:
            top = [l[:, 0].topk(2).values for l in lp]
            feat = t.cat([t.stack([z[:, 0], z[:, 0] - z[:, 1]], 1) for z in top], 1)
            action = t.from_numpy(gate["decisions"](feat.numpy(), m))
        else:
            for z, l in zip(top, lp):
                t.testing.assert_close(z, l[:, 0].topk(2).values)
        scores.append(
            t.stack([l.gather(2, val.unsqueeze(-1)).squeeze(-1) for l in lp], 1)
        )
        del outputs, lp
    scores = t.stack(scores, 1)
    return t.cat(
        [greedy(t.stack(hits, 1)), rank(scores), scores[:, :, :, 0].argmax(1)], 1
    ), action


def score(a, b, r, m):
    prompt = r[:, :20]
    pred, action = decide(a, b, prompt, m)
    matches = (candidates(prompt) == r[:, None, 20:]).all(-1)
    assert (matches.sum(1) == 1).all()
    return t.column_stack([pred, action, matches.long().argmax(1)]).numpy()


gate = runpy.run_path("../71/freeze.py")


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(1)
    rows = tables()
    raw = Path("../71/incumbent.json").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == json.loads(Path("../71/freeze.json").read_text())["sha256"]
    )
    m = json.loads(raw)
    gate["check"](m)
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
    for path in (
        __file__,
        "ranking.py",
        "../33/run.py",
        "../71/freeze.py",
        "../71/incumbent.json",
    ):
        key.update(Path(path).read_bytes())
    cache = Path("/tmp") / key.hexdigest()
    cache.mkdir(exist_ok=True)
    out = []
    for i, r in enumerate(rows.split(c["batch"])):
        f = cache / f"{i}.npy"
        if not f.exists():
            values = score(*models, r, m)
            np.save(cache / "tmp.npy", values)
            (cache / "tmp.npy").replace(f)
        out.append(np.load(f))
        print(i, flush=True)
    assert list(map(p["fingerprint"], models)) == hashes
    cols = [
        mode + "_" + method
        for mode in ("greedy", "rank", "first")
        for method in ("14m", "31m", "mean", "self", "transfer")
    ] + ["choice", "reference_row"]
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
