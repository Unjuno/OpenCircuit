from addition import np, json, Path, examples

import torch as t
import time, resource, sys, hashlib, runpy
from transformers import LlamaForCausalLM
from tokenizers import Tokenizer

sys.path.insert(1, "../212")


def replace(host, donor, start, perm):
    saved = []
    for h, d in [
        (host.key_cache, donor.key_cache),
        (host.value_cache, donor.value_cache),
    ]:
        for layer in range(start, start + 10):
            dest = h[layer][:, :, -1:]
            saved.append((dest, dest.clone()))
            src = d[layer][:, :, -1:]
            dest.copy_(src if perm is None else src[..., perm])
    return saved


@t.no_grad()
def batch(nets, x):
    states = [m.model(x, use_cache=True) for m in nets]
    space = [
        m.lm_head(s.last_hidden_state[:, -1]).argmax(1, keepdim=True)
        for m, s in zip(nets, states)
    ]
    assert t.equal(*space)
    after = [
        m.model(b, past_key_values=s.past_key_values, use_cache=True)
        for m, b, s in zip(nets, space, states)
    ]
    donor, host = [s.past_key_values for s in after]
    m = nets[1]
    tens = m.lm_head(after[1].last_hidden_state[:, -1]).argmax(1, keepdim=True)
    out = [space[1], tens]
    for start in [None, 0, 10, 20]:
        for scramble in [False] if start is None else [False, True]:
            perm = (
                np.random.default_rng(24401 + start).permutation(64)
                if scramble
                else None
            )
            saved = [] if start is None else replace(host, donor, start, perm)
            z = m.model(tens, past_key_values=host, use_cache=True)
            out.append(m.lm_head(z.last_hidden_state[:, -1]).argmax(1, keepdim=True))
            host.crop(x.shape[1] + 1)
            # DynamicCache concatenation changes storage. Restore the current buffers.
            if saved:
                for j, (dest, old) in enumerate(saved):
                    buf = (host.key_cache, host.value_cache)[j // 10][start + j % 10]
                    buf[:, :, -1:].copy_(old)
    return t.cat(out, 1).numpy()


def main():
    start = time.monotonic()
    t.set_num_threads(3)
    paths = ["/tmp/SmolLM2-135M" + k for k in ["", "-Instruct"]]
    tok = [Tokenizer.from_file(p + "/tokenizer.json") for p in paths]
    assert tok[0].get_vocab(False) == tok[1].get_vocab(False)
    rows = list(examples("train"))

    def encode(tokenizer):
        def ids(s):
            return tokenizer.encode(s, add_special_tokens=False).ids

        assert all(
            ids(q + y) == ids(q) + ids(y) and len(ids(y)) == 3 for q, y, _ in rows
        )
        return t.tensor([ids(q + y) for q, y, _ in rows])

    data = encode(tok[0])
    assert t.equal(data, encode(tok[1]))
    nets = [
        LlamaForCausalLM.from_pretrained(
            p, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for p in paths
    ]
    fp = runpy.run_path("../207/run.py")["source"]["p"]["fingerprint"]
    expected = json.loads(Path("../27/environment.json").read_text())["frozen"]
    assert list(map(fp, nets)) == expected
    key = hashlib.sha256(
        Path(__file__).read_bytes()
        + data.numpy().tobytes()
        + str((expected, t.__version__)).encode()
    )
    root = Path("/tmp") / key.hexdigest()
    root.mkdir(exist_ok=True)
    out = []
    for i, r in enumerate(data.split(32)):
        p = root / f"{i}.npy"
        if not p.exists():
            np.save(root / "tmp.npy", batch(nets, r[:, :-3]))
            (root / "tmp.npy").replace(p)
        out.append(np.load(p))
        print(i, flush=True)
    assert list(map(fp, nets)) == expected
    np.savetxt(
        "actions.csv",
        np.column_stack([data[:, -3:].numpy(), np.vstack(out)]),
        delimiter=",",
        fmt="%d",
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                frozen=expected,
                updated=0,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
