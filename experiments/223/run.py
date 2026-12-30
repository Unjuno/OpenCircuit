from data import pairs, sys, Path, json
import time, resource, runpy, hashlib
import numpy as np
import torch as t
from transformers import LlamaForCausalLM
from tokenizers import Tokenizer


def scales(i, v):
    z = t.ones(30, 9)
    z.view(-1)[i] = v
    return z


def transform(row):
    def hook(module, args):
        x = args[0]
        return (x * row.repeat_interleave(64),)

    return hook


def month(m, b, cache, z):
    handles = []
    try:
        for i, l in enumerate(m.model.layers):
            handles.append(
                l.self_attn.o_proj.register_forward_pre_hook(transform(z[i]))
            )
        out = []
        for _ in range(2):
            state = m.model(b, past_key_values=cache, use_cache=True)
            logits = m.lm_head(state.last_hidden_state[:, -1])
            out.append(logits)
            b = logits.argmax(1, keepdim=True)
        return t.stack(out, 1)
    finally:
        for handle in handles:
            handle.remove()


@t.no_grad()
def batch(m, x, choices, projection):
    b = x
    cache = None
    prefix = []
    for _ in range(4):
        state = m.model(b, past_key_values=cache, use_cache=True)
        cache = state.past_key_values
        hidden = state.last_hidden_state[:, -1]
        logits = m.lm_head(hidden)
        b = logits.argmax(1, keepdim=True)
        prefix.append(b)
    prefix = t.cat(prefix, 1)
    before = cache.get_seq_length()
    out = [prefix]
    lp = logits.double().log_softmax(1)
    top = lp.topk(2).values
    features = t.column_stack(
        [top[:, 0] - top[:, 1], -(lp.exp() * lp).sum(1), hidden.double() @ projection]
    )
    for i, v in choices:
        out.append(month(m, b, cache, scales(i, v)).argmax(-1))
        cache.crop(before)
    return t.column_stack([*out, features]).numpy()


def main():
    t.set_num_threads(3)
    start = time.monotonic()
    path = "/tmp/SmolLM2-135M"
    tok = Tokenizer.from_file(path + "/tokenizer.json")

    def ids(s):
        return tok.encode(s, add_special_tokens=False).ids

    name = "branches"
    data = [p for k in ["risk_train", "risk_cal", "risk_val"] for p in pairs(k)]
    projection = t.tensor(np.random.default_rng(22301).normal(size=(576, 16)) / 24)
    assert all(ids(q + y) == ids(q) + ids(y) and len(ids(y)) == 6 for q, y in data)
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
    choices = json.loads(Path("../219/lock.json").read_text())[:2]
    assert choices == [[207, 1], [207, 2]]
    key = hashlib.sha256(
        Path(__file__).read_bytes()
        + x.numpy().tobytes()
        + y.numpy().tobytes()
        + str((sha, choices, t.__version__)).encode()
    )
    root = Path("/tmp") / key.hexdigest()
    root.mkdir(exist_ok=True)
    out = []
    for i, (a, b) in enumerate(zip(x.split(32), y.split(32))):
        p = root / f"{i}.npz"
        if not p.exists():
            np.savez(
                root / "tmp.npz",
                np.column_stack([b.numpy(), batch(m, a, choices, projection)]),
            )
            (root / "tmp.npz").replace(p)
        with np.load(p) as r:
            out.append(r["arr_0"])
        print(name, i, flush=True)
    assert sha == fp(m)
    np.savetxt(name + ".csv", np.vstack(out), delimiter=",", fmt="%.14g")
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
