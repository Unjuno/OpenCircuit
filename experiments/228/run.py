import sys, json
from pathlib import Path

sys.path.insert(1, "../212")
from dates import tables
import time, resource, runpy, hashlib
import numpy as np
import torch as t
from transformers import LlamaForCausalLM
from tokenizers import Tokenizer


def hook_at(step):
    def hook(module, args):
        y = args[0].clone()
        y[:, :, :64] *= step
        return (y,)

    return hook


@t.no_grad()
def batch(m, x):
    cache = None
    b = x
    output = []
    for _ in range(4):
        z = m.model(b, past_key_values=cache, use_cache=True)
        cache = z.past_key_values
        b = m.lm_head(z.last_hidden_state[:, -1]).argmax(1, keepdim=True)
        output.append(b)
    fourth = b
    before = cache.get_seq_length()
    for first, last in [(1, 1), (1, 2)]:
        b = fourth
        for v in [first, last]:
            h = m.model.layers[23].self_attn.o_proj.register_forward_pre_hook(
                hook_at(v)
            )
            try:
                z = m.model(b, past_key_values=cache, use_cache=True)
                b = m.lm_head(z.last_hidden_state[:, -1]).argmax(1, keepdim=True)
                output.append(b)
            finally:
                h.remove()
        cache.crop(before)
    return t.cat(output, 1).numpy()


def render(q, y, k):
    if k & 2:
        q = q.replace("=>", "maps to")
    if k & 1:
        q, y = q.replace("/", "."), y.replace("/", ".")
    return q, y


def main():
    t.set_num_threads(3)
    start = time.monotonic()
    path = "/tmp/SmolLM2-135M"
    tok = Tokenizer.from_file(path + "/tokenizer.json")

    def ids(s):
        return tok.encode(s, add_special_tokens=False).ids

    groups = tables(json.loads(Path("config.yaml").read_text()))["factor"]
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
    lengths = {}
    for k in range(4):
        name = f"cell{k}"
        data = [render(q, y, k) for g in groups for q, y in g]
        assert all(ids(q + y) == ids(q) + ids(y) and len(ids(y)) == 6 for q, y in data)
        x = t.tensor([ids(q) for q, y in data])
        y = t.tensor([ids(y) for q, y in data])
        lengths[name] = x.shape[1]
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
                lengths=lengths,
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
