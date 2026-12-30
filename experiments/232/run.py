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


def hook(head, scale):
    def apply(module, args):
        y = args[0].clone()
        y[:, :, 64 * head : 64 * (head + 1)] *= scale
        return (y,)

    return apply


@t.no_grad()
def batch(m, x):
    state = m.model(x, use_cache=True)
    cache = state.past_key_values
    b = m.lm_head(state.last_hidden_state[:, -1]).argmax(1, keepdim=True)
    out = [b]
    for first, last in [(1, 1), (0.5, 1), (1, 2), (0.5, 2)]:
        token = b
        for layer, head, scale in [(20, 8, first), (23, 0, last)]:
            handle = m.model.layers[layer].self_attn.o_proj.register_forward_pre_hook(
                hook(head, scale)
            )
            try:
                z = m.model(token, past_key_values=cache, use_cache=True)
                token = m.lm_head(z.last_hidden_state[:, -1]).argmax(1, keepdim=True)
                out.append(token)
            finally:
                handle.remove()
        cache.crop(x.shape[1])
    return t.cat(out, 1).numpy()


def main():
    t.set_num_threads(2)
    start = time.monotonic()
    path = "/tmp/SmolLM2-135M"
    tok = Tokenizer.from_file(path + "/tokenizer.json")

    def ids(s):
        return tok.encode(s, add_special_tokens=False).ids

    name = "train"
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
    choices = json.loads(Path("../230/lock.json").read_text())[1]
    assert choices == [0, 188, 0]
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
        print(i, flush=True)
    assert fp(m) == sha
    np.savetxt(
        "sweep.csv",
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
