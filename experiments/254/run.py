import sys, json
from pathlib import Path

sys.path.insert(1, "../212")
from dates import tables
import time, resource, runpy, hashlib
import numpy as np
import torch as t
from transformers import LlamaForCausalLM
from tokenizers import Tokenizer


from lists import examples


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
    ids = np.argsort(-np.abs(g), kind="stable")[:8]
    shift = -0.25 * np.sign(g[ids])
    random = np.random.default_rng(25101).choice(270, 8, replace=False)
    out = np.ones((5, 270))
    out[1, ids] = 1 + shift
    out[2, ids[0]] = 1 + shift[0]
    out[3, ids] = 1 - shift
    out[4, random] = 1 + shift
    return out


@t.no_grad()
def batch(m, x, y, choices):
    state = m.model(x, use_cache=True)
    cache = state.past_key_values
    b = m.lm_head(state.last_hidden_state[:, -1]).argmax(1, keepdim=True)
    out = [y, b]
    g = np.zeros((2, 270))
    if choices is None:
        for i, j in enumerate((4, 7)):
            prefix = t.cat([x, y[:, : j - 1]], 1)
            local = m.model(prefix, use_cache=True).past_key_values
            with t.enable_grad():
                z = t.ones(30, 9, requires_grad=True)
                logits = step(m, y[:, j - 1 : j], local, z)
                loss = t.nn.functional.cross_entropy(logits, y[:, j], reduction="sum")
                g[i] = t.autograd.grad(loss, z)[0].flatten().numpy()
    else:
        for row in choices:
            token = b
            for j in range(8):
                if j in (0, 3, 6):
                    logits = step(
                        m,
                        token,
                        cache,
                        t.tensor(row[j // 3], dtype=t.float32).reshape(30, 9),
                    )
                else:
                    state = m.model(token, past_key_values=cache, use_cache=True)
                    logits = m.lm_head(state.last_hidden_state[:, -1])
                token = logits.argmax(1, keepdim=True)
                out.append(token)
            cache.crop(x.shape[1])
    return t.cat(out, 1).numpy(), g


def main():
    t.set_num_threads(3)
    start = time.monotonic()
    path = "/tmp/SmolLM2-135M-Instruct"
    tok = Tokenizer.from_file(path + "/tokenizer.json")

    def ids(s):
        return tok.encode(s, add_special_tokens=False).ids

    name = sys.argv[1]
    assert name in ["train", "screen"]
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
    choices = None if name == "train" else json.loads(Path("lock.json").read_text())
    total = np.zeros((2, 270))
    lengths = {}
    for op in ["sort", "reverse"]:
        data = list(examples(op))
        assert all(ids(q + y) == ids(q) + ids(y) and len(ids(y)) == 9 for q, y in data)
        x = t.tensor([ids(q) for q, y in data])
        y = t.tensor([ids(y) for q, y in data])
        lengths[op] = x.shape[1]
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
            print(name, op, i, flush=True)
        assert sha == fp(m)
        np.savetxt(
            name + "_" + op + ".csv",
            np.vstack(out),
            delimiter=",",
            fmt="%d",
        )
    if choices is None:
        np.savetxt("gradient.csv", total / 96, delimiter=",")
        first = json.loads(Path("../251/lock.json").read_text())[1]
        a, b = map(select, total)
        lock = [
            [first, a[i].tolist(), b[j].tolist()]
            for i, j in [(0, 0), (1, 0), (0, 1), (1, 1), (4, 4)]
        ]
        Path("lock.json").write_text(json.dumps(lock))
    Path(name + "_environment.json").write_text(
        json.dumps(
            dict(
                frozen=sha,
                updated=0,
                lengths=lengths,
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
