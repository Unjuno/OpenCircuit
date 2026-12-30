import sys, json
from pathlib import Path

sys.path.insert(1, "../212")
from dates import tables
import time, resource, runpy, hashlib
import numpy as np
import torch as t
from transformers import LlamaForCausalLM
from tokenizers import Tokenizer


from addition import examples


def step(m, b, cache, z):
    handles = []

    def hook(row):
        def apply(module, args):
            return (args[0] * row.repeat_interleave(64),)

        return apply

    try:
        for l, r in zip(m.model.layers, z):
            handles.append(l.self_attn.o_proj.register_forward_pre_hook(hook(r)))
        state = m.model(b, past_key_values=cache, use_cache=True)
        return m.lm_head(state.last_hidden_state[:, -1])
    finally:
        for h in handles:
            h.remove()


def select(g):
    pos, head = map(int, np.unravel_index(np.abs(g).argmax(), g.shape))
    v = 2 if g[pos, head] < 0 else 0
    alt = int(np.random.default_rng(23001).choice([h for h in range(270) if h != head]))
    return [
        [pos, head, 1],
        [pos, head, v],
        [pos, head, 2 - v],
        [pos, alt, v],
        [1, 207, 2],
    ]


@t.no_grad()
def batch(m, x, y, choices):
    state = m.model(x, use_cache=True)
    cache = state.past_key_values
    b = m.lm_head(state.last_hidden_state[:, -1]).argmax(1, keepdim=True)
    out = [y, b]
    grads = []
    if choices is None:
        keep = b[:, 0] == y[:, 0]
        for i in [1, 2]:
            with t.enable_grad():
                z = t.ones(30, 9, requires_grad=True)
                logits = step(m, b, cache, z)
                loss = t.nn.functional.cross_entropy(
                    logits[keep], y[keep, i], reduction="sum"
                )
                grads.append(t.autograd.grad(loss, z)[0].flatten().numpy())
            b = logits.argmax(1, keepdim=True)
            keep = keep & (b[:, 0] == y[:, i])
            out.append(b)
    else:
        for pos, head, v in choices:
            token = b
            for i in [0, 1]:
                z = t.ones(30, 9)
                if i == pos:
                    z.view(-1)[head] = v
                token = step(m, token, cache, z).argmax(1, keepdim=True)
                out.append(token)
            cache.crop(x.shape[1])
    return t.cat(out, 1).numpy(), np.array(grads)


def main():
    t.set_num_threads(2)
    start = time.monotonic()
    path = "/tmp/SmolLM2-135M"
    tok = Tokenizer.from_file(path + "/tokenizer.json")

    def ids(s):
        return tok.encode(s, add_special_tokens=False).ids

    name = sys.argv[1]
    assert name in ["train", "val"]
    data = [(q, y) for q, y, c in examples(name)]
    assert all(ids(q + y) == ids(q) + ids(y) and len(ids(y)) == 3 for q, y in data)
    x = t.tensor([ids(q) for q, y in data])
    y = t.tensor([ids(y) for q, y in data])
    m = (
        LlamaForCausalLM.from_pretrained(
            path, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
    )
    fp = runpy.run_path("../207/run.py")["source"]["p"]["fingerprint"]
    sha = fp(m)
    assert sha == json.loads(Path("../215/smol.json").read_text())["frozen"]
    choices = None if name == "train" else json.loads(Path("lock.json").read_text())
    total = np.zeros((2, 270))
    key = hashlib.sha256(
        Path(__file__).read_bytes()
        + x.numpy().tobytes()
        + str((sha, choices, t.__version__)).encode()
    )
    root = Path("/tmp") / key.hexdigest()
    root.mkdir(exist_ok=True)
    out = []
    for i, a in enumerate(x.split(32)):
        p = root / f"{i}.npz"
        if not p.exists():
            np.savez(
                root / "tmp.npz",
                *batch(m, a, y[i * 32 : (i + 1) * 32], choices),
            )
            (root / "tmp.npz").replace(p)
        with np.load(p) as r:
            out.append(r["arr_0"])
            if choices is None:
                total += r["arr_1"]
        print(name, i, flush=True)
    assert sha == fp(m)
    np.savetxt(
        name + ".csv",
        np.vstack(out),
        delimiter=",",
        fmt="%d",
    )
    if choices is None:
        np.savetxt("gradient.csv", total / len(x), delimiter=",")
        Path("lock.json").write_text(json.dumps(select(total)))
    Path(name + "_environment.json").write_text(
        json.dumps(
            dict(
                frozen=sha,
                updated=0,
                length=x.shape[1],
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
