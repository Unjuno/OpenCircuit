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


def hook_at(head, scale):
    def hook(module, args):
        y = args[0].clone()
        y[:, :, head * 64 : (head + 1) * 64] *= scale
        return (y,)

    return hook


@t.no_grad()
def batch(m, x):
    cache = None
    b = x
    output = []
    for _ in range(2):
        z = m.model(b, past_key_values=cache, use_cache=True)
        cache = z.past_key_values
        b = m.lm_head(z.last_hidden_state[:, -1]).argmax(1, keepdim=True)
        output.append(b)
    before = cache.get_seq_length()
    for i, v in [(207, 1), (207, 2), (207, 0), (170, 2)]:
        h = m.model.layers[i // 9].self_attn.o_proj.register_forward_pre_hook(
            hook_at(i % 9, v)
        )
        try:
            z = m.model(b, past_key_values=cache, use_cache=True)
            output.append(m.lm_head(z.last_hidden_state[:, -1]).argmax(1, keepdim=True))
        finally:
            h.remove()
        cache.crop(before)
    return t.cat(output, 1).numpy()


def main():
    t.set_num_threads(2)
    start = time.monotonic()
    path = "/tmp/SmolLM2-135M"
    tok = Tokenizer.from_file(path + "/tokenizer.json")

    def ids(s):
        return tok.encode(s, add_special_tokens=False).ids

    name = "answers"
    data = [(q, y) for q, y, c in examples()]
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
    choices = json.loads(Path("../219/lock.json").read_text())
    assert choices == [[207, 1], [207, 2], [207, 0], [170, 2]]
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
                batch(m, a),
            )
            (root / "tmp.npz").replace(p)
        with np.load(p) as r:
            out.append(r["arr_0"])
        print(name, i, flush=True)
    assert sha == fp(m)
    np.savetxt(
        name + ".csv",
        np.column_stack([y.numpy(), np.vstack(out)]),
        delimiter=",",
        fmt="%d",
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
