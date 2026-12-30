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
def batch(m, x, y, choices):
    b = x
    cache = None
    prefix = []
    for _ in range(4):
        state = m.model(b, past_key_values=cache, use_cache=True)
        cache = state.past_key_values
        b = m.lm_head(state.last_hidden_state[:, -1]).argmax(1, keepdim=True)
        prefix.append(b)
    prefix = t.cat(prefix, 1)
    before = cache.get_seq_length()
    out = [y, prefix]
    if choices is None:
        with t.enable_grad():
            z = t.ones(30, 9, requires_grad=True)
            logits = month(m, b, cache, z)
            keep = (prefix == y[:, :4]).all(1) & (t.arange(len(x)) % 4 != 0)
            losses = t.nn.functional.cross_entropy(
                logits.flatten(0, 1), y[:, 4:].reshape(-1), reduction="none"
            ).view(-1, 2)
            grad = t.autograd.grad(losses[keep].sum(), z)[0]
            out.append(logits.argmax(-1))
        return t.cat(out, 1).numpy(), grad.numpy(), int(keep.sum())
    for i, v in choices:
        out.append(month(m, b, cache, scales(i, v)).argmax(-1))
        cache.crop(before)
    return t.cat(out, 1).numpy(), np.zeros((30, 9)), 0


def select(grad):
    assert np.isfinite(grad).all() and np.abs(grad).max() > 0
    i = int(np.abs(grad).argmax())
    v = 0 if grad.flat[i] > 0 else 2
    j = int(np.random.default_rng(21901).choice([k for k in range(270) if k != i]))
    return [[i, 1], [i, v], [i, 2 - v], [j, v]]


def main(train):
    t.set_num_threads(2)
    start = time.monotonic()
    path = "/tmp/SmolLM2-135M"
    tok = Tokenizer.from_file(path + "/tokenizer.json")

    def ids(s):
        return tok.encode(s, add_special_tokens=False).ids

    name = "train" if train else "val"
    data = pairs("grad_" + name)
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
    choices = None if train else json.loads(Path("lock.json").read_text())
    key = hashlib.sha256(
        Path(__file__).read_bytes()
        + x.numpy().tobytes()
        + y.numpy().tobytes()
        + str((sha, choices, t.__version__)).encode()
    )
    root = Path("/tmp") / key.hexdigest()
    root.mkdir(exist_ok=True)
    out = []
    total = np.zeros((30, 9))
    n = 0
    for i, (a, b) in enumerate(zip(x.split(32), y.split(32))):
        p = root / f"{i}.npz"
        if not p.exists():
            np.savez(root / "tmp.npz", *batch(m, a, b, choices))
            (root / "tmp.npz").replace(p)
        with np.load(p) as r:
            out.append(r["arr_0"])
            total += r["arr_1"]
            n += int(r["arr_2"])
        print(name, i, flush=True)
    assert sha == fp(m)
    np.savetxt(name + ".csv", np.vstack(out), delimiter=",", fmt="%d")
    if train:
        assert n
        grad = total / n
        np.savetxt("gradient.csv", grad, delimiter=",")
        Path("lock.json").write_text(json.dumps(select(grad)))
    Path(name + "_environment.json").write_text(
        json.dumps(
            dict(
                frozen=sha,
                updated=0,
                eligible=n if train else None,
                length=x.shape[1],
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    assert sys.argv[1] in ["train", "val"]
    main(sys.argv[1] == "train")
