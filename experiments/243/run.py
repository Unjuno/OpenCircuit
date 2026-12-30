import sys, json
from pathlib import Path

sys.path.insert(1, "../212")
from dates import tables
import time, resource, runpy, hashlib
import numpy as np
import torch as t
from transformers import LlamaForCausalLM
from tokenizers import Tokenizer


from addition import crossed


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


def patch(cache, states, key, value):
    for buffers, i, which in [(cache.key_cache, 0, key), (cache.value_cache, 1, value)]:
        for layer, buf in enumerate(buffers):
            buf[:, :, -1:, :].copy_(states[which][i][layer])


@t.no_grad()
def batch(m, x, choices, tokens):
    state = m.model(x, use_cache=True)
    cache = state.past_key_values
    b = m.lm_head(state.last_hidden_state[:, -1]).argmax(1, keepdim=True)
    states = []
    for i, row in enumerate(choices):
        logits = step(m, b, cache, t.tensor(row, dtype=t.float32).reshape(30, 9))
        assert t.equal(logits.argmax(1), tokens[:, i])
        states.append(
            [
                [buf[:, :, -1:, :].clone() for buf in buffers]
                for buffers in (cache.key_cache, cache.value_cache)
            ]
        )
        if i == 0:
            cache.crop(x.shape[1])
    out = []
    for key, value in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        patch(cache, states, key, value)
        z = m.model(tokens[:, :1], past_key_values=cache, use_cache=True)
        out.append(m.lm_head(z.last_hidden_state[:, -1]).argmax(1))
        cache.crop(x.shape[1] + 1)
    return t.column_stack(out).numpy()


def main():
    t.set_num_threads(3)
    start = time.monotonic()
    path = "/tmp/SmolLM2-135M-Instruct"
    tok = Tokenizer.from_file(path + "/tokenizer.json")

    def ids(s):
        return tok.encode(s, add_special_tokens=False).ids

    name = "screen"
    assert name in ["train", "screen"]
    data = [(q, y) for q, y, c in crossed()]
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
    assert sha == json.loads(Path("../27/environment.json").read_text())["frozen"][1]
    choices = json.loads(Path("../235/lock.json").read_text())[:2]
    total = np.zeros(270)
    tokens = t.tensor(
        np.loadtxt("../241/screen.csv", delimiter=",")[:, [1, 3]], dtype=t.long
    )
    key = hashlib.sha256(
        Path(__file__).read_bytes()
        + x.numpy().tobytes()
        + tokens.numpy().tobytes()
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
                batch(m, a, choices, tokens[i * 32 : (i + 1) * 32]),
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
        fmt="%.14g",
    )
    Path("environment.json").write_text(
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
